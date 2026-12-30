"""Live trainer: advances the real model and atomically publishes snapshots."""
import json
import os
import time
from datetime import datetime, timezone

from simulation.model import EmergenceModel, INFERENCE_MODES, TOPOLOGIES
from simulation.topology import graph_metrics

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LIVE_JSON = os.path.join(RESULTS_DIR, "live_dashboard.json")
CONTROL_JSON = os.path.join(RESULTS_DIR, "control.json")


def _env_model():
    return EmergenceModel(
        num_agents=int(os.getenv("NUM_AGENTS", "8")),
        num_states=int(os.getenv("NUM_STATES", "8")),
        noise_level=float(os.getenv("NOISE_LEVEL", "0.35")),
        coupling_alpha=float(os.getenv("COUPLING_ALPHA", "0.35")),
        observation_weight=float(os.getenv("OBSERVATION_WEIGHT", "1.0")),
        topology=os.getenv("TOPOLOGY", "ring"),
        seed=int(os.getenv("SEED", "777")),
        state_change_probability=float(os.getenv("STATE_CHANGE_PROBABILITY", "0.002")),
        small_world_degree=int(os.getenv("SMALL_WORLD_DEGREE", "4")),
        small_world_rewiring=float(os.getenv("SMALL_WORLD_REWIRING", "0.25")),
        inference_mode=os.getenv("INFERENCE_MODE", "log_linear"),
        recovery_accuracy_threshold=float(os.getenv("RECOVERY_ACCURACY_THRESHOLD", "0.75")),
        recovery_sustained_window=int(os.getenv("RECOVERY_SUSTAINED_WINDOW", "5")),
        calibration_bins=int(os.getenv("CALIBRATION_BINS", "10")),
        communication=os.getenv("INFERENCE_MODE", "log_linear") != "exact_bayes",
        agent_mode=os.getenv("AGENT_MODE", "homogeneous"),
        heterogeneity_strength=float(os.getenv("HETEROGENEITY_STRENGTH", "0")),
        adversary_fraction=float(os.getenv("ADVERSARY_FRACTION", "0")),
        adversary_strength=float(os.getenv("ADVERSARY_STRENGTH", "0.8")),
        adversary_strategy=os.getenv("ADVERSARY_STRATEGY", "fixed_false"),
        dynamic_topology=os.getenv("DYNAMIC_TOPOLOGY", "0") == "1",
        dynamic_rewire_interval=int(os.getenv("DYNAMIC_REWIRE_INTERVAL", "25")),
        dynamic_rewire_probability=float(os.getenv("DYNAMIC_REWIRE_PROBABILITY", "0.1")),
        forgetting_rate=float(os.getenv("FORGETTING_RATE", "0.01")) if os.getenv("INFERENCE_MODE", "log_linear") != "exact_bayes" else 0.0,
    )


def _atomic_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


class Trainer:
    def __init__(self, model=None, step_delay=0.25):
        self.model = model or _env_model()
        if step_delay < 0:
            raise ValueError("step_delay must be >= 0")
        self.step_delay = step_delay
        os.makedirs(RESULTS_DIR, exist_ok=True)
        self._control_mtime = 0
        self._publish_count = 0
        self._last_calibration = None

    def _apply_control(self):
        try:
            mtime = os.path.getmtime(CONTROL_JSON)
            if mtime <= self._control_mtime:
                return False
            self._control_mtime = mtime
            with open(CONTROL_JSON, encoding="utf-8") as f:
                c = json.load(f)
            if not isinstance(c, dict):
                raise ValueError("control must be an object")
            current = self.model
            topology = c.get("topology", current.topology)
            if topology not in TOPOLOGIES:
                raise ValueError("invalid topology")
            inference_mode = c.get("inference_mode", current.inference_mode)
            if inference_mode not in INFERENCE_MODES:
                raise ValueError("invalid inference_mode")
            if inference_mode == "exact_bayes" and topology != "isolated":
                raise ValueError("exact_bayes requires isolated topology")
            seed = c.get("seed")
            if seed is None:
                seed = int(time.time()) % 1_000_000
            if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 999_999:
                raise ValueError("invalid seed")
            if not isinstance(c.get("reset", True), bool):
                raise ValueError("reset must be a boolean")
            updates = {
                "noise_level": float(c.get("noise_level", current.noise_level)),
                "coupling_alpha": float(c.get("coupling_alpha", current.coupling_alpha)),
                "communication": topology != "isolated" and inference_mode != "exact_bayes",
                "topology": str(topology),
                "inference_mode": inference_mode,
                "agent_mode": c.get("agent_mode", current.agent_mode),
                "heterogeneity_strength": float(c.get("heterogeneity_strength", current.heterogeneity_strength)),
                "adversary_fraction": float(c.get("adversary_fraction", current.adversary_fraction)),
                "adversary_strength": float(c.get("adversary_strength", current.adversary_strength)),
                "adversary_strategy": c.get("adversary_strategy", current.adversary_strategy),
                "dynamic_topology": c.get("dynamic_topology", current.dynamic_topology),
                "dynamic_rewire_interval": int(c.get("dynamic_rewire_interval", current.dynamic_rewire_interval)),
                "dynamic_rewire_probability": float(c.get("dynamic_rewire_probability", current.dynamic_rewire_probability)),
            }
            if inference_mode == "exact_bayes":
                updates.update(agent_mode="homogeneous", heterogeneity_strength=0.0,
                               adversary_fraction=0.0, dynamic_topology=False)
            if c.get("reset", True) is False:
                current.apply_parameters(**updates)
                print(f"control applied without reset: topology={topology}", flush=True)
                return True
            cfg = current.config_dict(); cfg.update(updates)
            cfg["seed"] = seed
            if inference_mode == "exact_bayes":
                cfg.update(forgetting_rate=0.0, observation_weight=1.0)
            self.model = EmergenceModel(**cfg)  # construct first; replace only if valid
            print(f"control applied: topology={topology} seed={seed}", flush=True)
            return True
        except FileNotFoundError:
            return False
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            print(f"invalid control ignored: {exc}", flush=True)
            return False

    def publish_once(self):
        self._apply_control()
        # Free-tier budget: full calibration summary (ECE/Brier decomposition
        # over rolling history) is recomputed every 4th snapshot (~1s at the
        # default 0.25s step delay) and carried forward between recomputes.
        self._publish_count += 1
        full = (self._publish_count % 4 == 1)
        data = self.model.step(lightweight=not full)
        if full:
            self._last_calibration = data["calibration"]
        else:
            data["calibration"] = self._last_calibration
        now = time.time()
        data["last_update"] = datetime.fromtimestamp(now, timezone.utc).isoformat()
        data["last_update_epoch"] = now
        _atomic_json(LIVE_JSON, data)
        return data

    def train(self):
        while True:
            data = self.publish_once()
            if data["step"] % 20 == 0:
                print(
                    f"step={data['step']} H={data['entropy']:.4f} KL={data['kl']:.4f} "
                    f"Brier={data['brier_score']:.4f} acc={data['accuracy']:.2f} "
                    f"consensus={data['consensus']:.2f}",
                    flush=True,
                )
            time.sleep(self.step_delay)

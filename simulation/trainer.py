"""Live trainer: advances the real model and atomically publishes snapshots."""
import json, os, time
from simulation.model import EmergenceModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LIVE_JSON = os.path.join(RESULTS_DIR, "live_dashboard.json")
CONTROL_JSON = os.path.join(RESULTS_DIR, "control.json")

class Trainer:
    def __init__(self, model=None, step_delay=0.25):
        self.model = model or EmergenceModel(
            num_agents=int(os.getenv("NUM_AGENTS", "8")),
            num_states=int(os.getenv("NUM_STATES", "8")),
            noise_level=float(os.getenv("NOISE_LEVEL", "0.35")),
            coupling_alpha=float(os.getenv("COUPLING_ALPHA", "0.35")),
            topology=os.getenv("TOPOLOGY", "ring"),
            seed=int(os.getenv("SEED", "777")),
        )
        self.step_delay = step_delay
        os.makedirs(RESULTS_DIR, exist_ok=True)
        self._control_mtime = 0

    def _apply_control(self):
        try:
            mtime = os.path.getmtime(CONTROL_JSON)
            if mtime <= self._control_mtime:
                return
            self._control_mtime = mtime
            with open(CONTROL_JSON, encoding="utf-8") as f:
                c = json.load(f)
            self.model = EmergenceModel(
                num_agents=self.model.num_agents, num_states=self.model.num_states,
                noise_level=float(c["noise_level"]), coupling_alpha=float(c["coupling_alpha"]),
                communication=bool(c["communication"]), topology=str(c["topology"]),
                seed=int(time.time()) % 1_000_000)
            print(f"control applied: {c}", flush=True)
        except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass

    def train(self):
        while True:
            self._apply_control()
            data = self.model.step()
            data["last_update"] = time.ctime()
            tmp = LIVE_JSON + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, LIVE_JSON)
            if data["step"] % 20 == 0:
                print(f"step={data['step']} H={data['entropy']:.4f} KL={data['kl']:.4f} "
                      f"acc={data['accuracy']:.2f} consensus={data['consensus']:.2f}", flush=True)
            time.sleep(self.step_delay)

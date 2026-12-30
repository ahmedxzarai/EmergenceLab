"""Decentralized belief dynamics for EmergenceLab v8.

Hidden state -> noisy local observations -> neighbour-only belief exchange ->
Bayesian observation update plus log-linear social aggregation (default), or a distinct exact Bayesian HMM filter condition. Every dashboard metric is computed from
the same agent beliefs: entropy, KL, Jensen-Shannon disagreement, mutual
information, accuracy, consensus, Brier score, log loss, confidence, margin,
and recovery after hidden-state transitions.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from simulation.calibration import brier_decomposition, calibration_summary, expected_calibration_error, reliability_bins
from simulation.recovery import RecoveryTracker
from simulation.agents import ADVERSARY_STRATEGIES, AGENT_MODES, adversary_target, build_profiles, select_adversaries
from simulation.topology import dynamic_rewire, graph_metrics, watts_strogatz_adjacency

EPS = 1e-12
TOPOLOGIES = ("isolated", "ring", "star", "small_world", "complete")
RECOVERY_ACCURACY = 0.75
INFERENCE_MODES = ("log_linear", "exact_bayes", "hybrid")

def exact_filter_step(beliefs, likelihood, transition_probability):
    """Exact HMM prediction+observation update for independent agents.

    Transition: stay with prob 1-q, move to each other state with q/(K-1).
    Exact conditional on prior, known q/noise likelihood, and own observations.
    """
    b=normalize(beliefs); k=b.shape[-1]; q=float(transition_probability)
    predicted=(1-q)*b + (q/(k-1))*(1-b) if k>1 else b
    return normalize(predicted*np.asarray(likelihood,dtype=float))

def social_log_linear_update(prior_log, local_log_belief, adjacency, coupling):
    """Log-linear neighbour aggregation; coupling may be scalar or per-agent."""
    degree=adjacency.sum(axis=1,keepdims=True)
    neighbour=(adjacency@prior_log)/np.maximum(degree,1)
    c=np.asarray(coupling,dtype=float)
    if c.ndim==1: c=c[:,None]
    c=np.clip(c,0.0,1.0)
    return np.where((degree[:,0]>0)[:,None],(1-c)*local_log_belief+c*neighbour,local_log_belief)

def apply_forgetting(beliefs,rate):
    b=normalize(beliefs); return normalize((1-rate)*b+rate/b.shape[-1])


def normalize(x):
    x = np.asarray(x, dtype=float)
    x = np.clip(x, EPS, None)
    return x / x.sum(axis=-1, keepdims=True)


def entropy(p):
    p = normalize(p)
    return -np.sum(p * np.log(p), axis=-1)


def kl_matrix(beliefs):
    b = normalize(beliefs)
    return np.sum(b[:, None, :] * np.log(b[:, None, :] / b[None, :, :]), axis=2)


def js_divergence_matrix(beliefs):
    """Pairwise Jensen-Shannon divergence in nats, bounded by ln(2)."""
    b = normalize(beliefs)
    midpoint = 0.5 * (b[:, None, :] + b[None, :, :])
    left = np.sum(b[:, None, :] * np.log(b[:, None, :] / midpoint), axis=2)
    right = np.sum(b[None, :, :] * np.log(b[None, :, :] / midpoint), axis=2)
    return 0.5 * (left + right)


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


@dataclass
class EmergenceModel:
    num_agents: int = 8
    num_states: int = 8
    noise_level: float = 0.35
    coupling_alpha: float = 0.35
    observation_weight: float = 1.0
    communication: bool = True
    topology: str = "ring"
    seed: int = 777
    state_change_probability: float = 0.002
    forgetting_rate: float = 0.01
    small_world_degree: int = 4
    small_world_rewiring: float = 0.25
    inference_mode: str = "log_linear"
    recovery_accuracy_threshold: float = RECOVERY_ACCURACY
    recovery_sustained_window: int = 5
    calibration_bins: int = 10
    agent_mode: str = "homogeneous"
    heterogeneity_strength: float = 0.0
    adversary_fraction: float = 0.0
    adversary_strength: float = 0.8
    adversary_strategy: str = "fixed_false"
    dynamic_topology: bool = False
    dynamic_rewire_interval: int = 25
    dynamic_rewire_probability: float = 0.1

    def __post_init__(self):
        self._validate()
        # Normalize numeric types so snapshots are plain JSON values.
        self.num_agents = int(self.num_agents)
        self.num_states = int(self.num_states)
        self.seed = int(self.seed)
        self.small_world_degree = int(self.small_world_degree)
        self.recovery_sustained_window=int(self.recovery_sustained_window); self.calibration_bins=int(self.calibration_bins)
        for name in (
            "noise_level", "coupling_alpha", "observation_weight",
            "state_change_probability", "forgetting_rate", "small_world_rewiring", "recovery_accuracy_threshold",
            "heterogeneity_strength", "adversary_fraction", "adversary_strength", "dynamic_rewire_probability",
        ):
            setattr(self, name, float(getattr(self, name)))

        self.rng = np.random.default_rng(self.seed)
        self.step_count = 0
        self.true_state = int(self.rng.integers(self.num_states))
        # Weak, diverse priors: agents do not begin in consensus.
        self.beliefs = normalize(
            self.rng.dirichlet(np.ones(self.num_states) * 2.0, size=self.num_agents)
        )
        self.adjacency = self._build_topology()
        self._graph_metrics = graph_metrics(self.adjacency)
        self.profiles = build_profiles(self.num_agents, self.noise_level, self.agent_mode, self.heterogeneity_strength, self.seed)
        self.is_adversary = select_adversaries(self.num_agents, self.adversary_fraction, self.seed)
        self._dynamic_rng = np.random.default_rng((self.seed + 0xD17A) % 2**32)
        self.dynamic_rewire_count = 0
        self.adversary_target_state = None

        self.state_change_count = 0
        self.last_state_change_step = None
        self.recovery_tracker = RecoveryTracker(self.recovery_accuracy_threshold, self.recovery_sustained_window)
        self._cal_confidence=deque(maxlen=20000); self._cal_correct=deque(maxlen=20000)
        self._pop_confidence=deque(maxlen=5000); self._pop_correct=deque(maxlen=5000)
        self._brier_forecasts=deque(maxlen=100000); self._brier_outcomes=deque(maxlen=100000)

    def _validate(self):
        if not _is_int(self.num_agents) or not 2 <= self.num_agents <= 128:
            raise ValueError("num_agents must be an integer in [2, 128]")
        if not _is_int(self.num_states) or not 2 <= self.num_states <= 64:
            raise ValueError("num_states must be an integer in [2, 64]")
        if not _is_int(self.seed) or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed must be an integer in [0, 2^32-1]")
        if not isinstance(self.communication, bool):
            raise ValueError("communication must be a boolean")
        if self.topology not in TOPOLOGIES:
            raise ValueError(f"topology must be one of {TOPOLOGIES}")
        ranges = {
            "noise_level": (0.0, 1.0, True),          # upper exclusive
            "coupling_alpha": (0.0, 1.0, False),
            "observation_weight": (0.0, 10.0, False),  # lower exclusive below
            "state_change_probability": (0.0, 1.0, False),
            "forgetting_rate": (0.0, 1.0, True),
            "small_world_rewiring": (0.0, 1.0, False),
        }
        for name, (low, high, upper_exclusive) in ranges.items():
            value = getattr(self, name)
            if not _is_number(value) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number")
            value = float(value)
            if name == "observation_weight":
                valid = low < value <= high
            elif upper_exclusive:
                valid = low <= value < high
            else:
                valid = low <= value <= high
            if not valid:
                raise ValueError(f"{name} is outside its valid range")
        if self.inference_mode not in INFERENCE_MODES:
            raise ValueError(f"inference_mode must be one of {INFERENCE_MODES}")
        if self.inference_mode == "exact_bayes" and (self.communication or float(self.forgetting_rate) != 0.0 or float(self.observation_weight) != 1.0):
            raise ValueError("exact_bayes requires communication=False, forgetting_rate=0, observation_weight=1")
        if not _is_number(self.recovery_accuracy_threshold) or not math.isfinite(float(self.recovery_accuracy_threshold)) or not 0 < float(self.recovery_accuracy_threshold) <= 1:
            raise ValueError("recovery_accuracy_threshold must be in (0,1]")
        if not _is_int(self.recovery_sustained_window) or not 1 <= self.recovery_sustained_window <= 1000:
            raise ValueError("recovery_sustained_window must be an integer in [1,1000]")
        if not _is_int(self.calibration_bins) or not 2 <= self.calibration_bins <= 50:
            raise ValueError("calibration_bins must be an integer in [2,50]")
        if self.agent_mode not in AGENT_MODES:
            raise ValueError(f"agent_mode must be one of {AGENT_MODES}")
        if self.adversary_strategy not in ADVERSARY_STRATEGIES:
            raise ValueError(f"adversary_strategy must be one of {ADVERSARY_STRATEGIES}")
        if not isinstance(self.dynamic_topology, bool):
            raise ValueError("dynamic_topology must be a boolean")
        for name, low, high in (("heterogeneity_strength",0.0,1.0),("adversary_fraction",0.0,0.5),("adversary_strength",0.0,1.0),("dynamic_rewire_probability",0.0,1.0)):
            value=getattr(self,name)
            if not _is_number(value) or not math.isfinite(float(value)) or not low <= float(value) <= high:
                raise ValueError(f"{name} must be in [{low},{high}]")
        if not _is_int(self.dynamic_rewire_interval) or not 1 <= self.dynamic_rewire_interval <= 10000:
            raise ValueError("dynamic_rewire_interval must be an integer in [1,10000]")
        if self.inference_mode == "exact_bayes" and (self.agent_mode != "homogeneous" or float(self.adversary_fraction) != 0.0 or self.dynamic_topology):
            raise ValueError("exact_bayes requires homogeneous agents, no adversaries, static topology")
        if (
            not _is_int(self.small_world_degree)
            or self.small_world_degree < 2
            or self.small_world_degree % 2 != 0
            or self.small_world_degree > 32
        ):
            raise ValueError("small_world_degree must be an even integer in [2, 32]")

    def _build_topology(self):
        n = self.num_agents
        a = np.zeros((n, n), dtype=float)
        if self.topology == "complete":
            a[:] = 1
        elif self.topology == "ring":
            for i in range(n):
                a[i, (i - 1) % n] = a[i, (i + 1) % n] = 1
        elif self.topology == "star":
            a[0, 1:] = a[1:, 0] = 1
        elif self.topology == "small_world":
            a = self._small_world_adjacency()
        elif self.topology == "isolated":
            pass
        np.fill_diagonal(a, 0)
        return a

    def _small_world_adjacency(self):
        return watts_strogatz_adjacency(self.num_agents,self.small_world_degree,self.small_world_rewiring,self.seed)


    def apply_parameters(self, **updates):
        """Parameter-only update preserving beliefs/step/RNG (validated)."""
        allowed = {"noise_level","coupling_alpha","communication","topology","inference_mode",
                   "agent_mode","heterogeneity_strength","adversary_fraction","adversary_strength",
                   "adversary_strategy","dynamic_topology","dynamic_rewire_interval","dynamic_rewire_probability"}
        unknown = set(updates) - allowed
        if unknown:
            raise ValueError(f"unsupported parameter update: {sorted(unknown)}")
        # Validate by constructing a throwaway model with merged config.
        merged = {**self.config_dict(), **updates}
        merged.pop("calibration_bins", None)
        EmergenceModel(num_agents=self.num_agents, num_states=self.num_states,
                       calibration_bins=self.calibration_bins, **{k: merged[k] for k in merged if k not in ("num_agents","num_states")})
        for k, v in updates.items():
            setattr(self, k, v)
        if self.inference_mode == "exact_bayes":
            self.communication = False; self.forgetting_rate = 0.0; self.observation_weight = 1.0
        self.profiles = build_profiles(self.num_agents, self.noise_level, self.agent_mode, self.heterogeneity_strength, self.seed)
        self.is_adversary = select_adversaries(self.num_agents, self.adversary_fraction, self.seed)
        self.adjacency = self._build_topology(); self._graph_metrics = graph_metrics(self.adjacency)
        return self

    def _observations(self):
        """Noisy categorical observations, independently sampled per agent."""
        agent_noise = self.profiles["noise"]
        correct = self.rng.random(self.num_agents) >= agent_noise
        # Wrong observations are uniform over the K-1 non-true states, exactly
        # matching the likelihood below: P(obs=true)=1-noise,
        # P(obs=specific wrong state)=noise/(K-1).
        wrong_offset = self.rng.integers(1, self.num_states, size=self.num_agents)
        observed = (self.true_state + wrong_offset) % self.num_states
        observed[correct] = self.true_state
        likelihood = np.repeat(
            (agent_noise / max(self.num_states - 1, 1))[:, None], self.num_states, axis=1
        )
        likelihood[np.arange(self.num_agents), observed] = 1.0 - agent_noise
        return observed, normalize(likelihood)

    def step(self, lightweight=False):
        transitioned = False
        if self.rng.random() < self.state_change_probability:
            choices = [s for s in range(self.num_states) if s != self.true_state]
            self.true_state = int(self.rng.choice(choices))
            transitioned = True

        observed, likelihood = self._observations()
        if self.inference_mode == "exact_bayes":
            self.beliefs = exact_filter_step(self.beliefs, likelihood, self.state_change_probability)
        else:
            prior = normalize(self.beliefs)
            if self.inference_mode == "hybrid":
                # Exact HMM transition prediction, then observation update,
                # then (non-exact) log-linear social aggregation + forgetting.
                q = self.state_change_probability
                prior = normalize((1-q)*prior + (q/max(self.num_states-1,1))*(1-prior))
            prior_log = np.log(prior)
            weights = self.observation_weight * self.profiles["expertise"]
            log_belief = prior_log + weights[:, None] * np.log(likelihood)
            # Stubbornness: retain a fraction of the prior against new evidence.
            stubborn = self.profiles["stubbornness"][:, None]
            log_belief = (1-stubborn)*log_belief + stubborn*prior_log
            if self.communication and self.adjacency.sum() > 0:
                coupling_i = np.clip(self.coupling_alpha * self.profiles["trust"], 0.0, 1.0)
                log_belief = social_log_linear_update(prior_log, log_belief, self.adjacency, coupling_i)
            updated = normalize(np.exp(log_belief - log_belief.max(axis=1, keepdims=True)))
            self.beliefs = apply_forgetting(updated, self.forgetting_rate)
            if self.is_adversary.any():
                # Synthetic misinformation: adversaries broadcast toward a
                # labelled false target. Simulation condition only.
                target = adversary_target(self.true_state, self.num_states, self.adversary_strategy, self.step_count)
                self.adversary_target_state = target
                false_belief = np.full(self.num_states, 0.02/max(self.num_states-1,1))
                false_belief[target] = 0.98
                adv = self.is_adversary
                self.beliefs[adv] = normalize(
                    (1-self.adversary_strength)*self.beliefs[adv] + self.adversary_strength*false_belief
                )
            else:
                self.adversary_target_state = None
        self.step_count += 1
        if self.dynamic_topology and self.step_count % self.dynamic_rewire_interval == 0:
            self.adjacency, rewired = dynamic_rewire(self.adjacency, self.dynamic_rewire_probability, self._dynamic_rng)
            self.dynamic_rewire_count += rewired
            self._graph_metrics = graph_metrics(self.adjacency)

        if transitioned:
            self.state_change_count += 1
            self.last_state_change_step = self.step_count
            self.recovery_tracker.start(self.step_count)
        accuracy = float(np.mean(np.argmax(self.beliefs, axis=1) == self.true_state))
        self.recovery_tracker.observe(self.step_count, accuracy)
        self._record_calibration()
        return self.snapshot(observed, lightweight=lightweight)

    def _record_calibration(self):
        b=normalize(self.beliefs); decisions=np.argmax(b,axis=1); conf=b[np.arange(len(b)),decisions]
        self._cal_confidence.extend(conf.tolist()); self._cal_correct.extend((decisions==self.true_state).astype(float).tolist())
        mean=b.mean(axis=0); pop_decision=int(np.argmax(mean))
        self._pop_confidence.append(float(mean[pop_decision])); self._pop_correct.append(float(pop_decision==self.true_state))
        outcomes=np.zeros_like(b); outcomes[:,self.true_state]=1
        self._brier_forecasts.extend(b.ravel().tolist()); self._brier_outcomes.extend(outcomes.ravel().tolist())

    def calibration_dict(self):
        return {"individual_agent":calibration_summary(list(self._cal_confidence),list(self._cal_correct),self.calibration_bins),
                "population_mean_belief":calibration_summary(list(self._pop_confidence),list(self._pop_correct),self.calibration_bins),
                "brier_decomposition_binary_agent_state":brier_decomposition(list(self._brier_forecasts),list(self._brier_outcomes),self.calibration_bins),
                "scope":"live cumulative since reset, capped rolling storage; top-label ECE"}

    def config_dict(self):
        return {
            "num_agents": self.num_agents,
            "num_states": self.num_states,
            "noise_level": self.noise_level,
            "coupling_alpha": self.coupling_alpha,
            "observation_weight": self.observation_weight,
            "communication": self.communication,
            "topology": self.topology,
            "seed": self.seed,
            "state_change_probability": self.state_change_probability,
            "forgetting_rate": self.forgetting_rate,
            "small_world_degree": self.small_world_degree,
            "small_world_rewiring": self.small_world_rewiring,
            "recovery_accuracy_threshold": self.recovery_accuracy_threshold,
            "recovery_sustained_window": self.recovery_sustained_window,
            "inference_mode": self.inference_mode,
            "calibration_bins": self.calibration_bins,
            "agent_mode": self.agent_mode,
            "heterogeneity_strength": self.heterogeneity_strength,
            "adversary_fraction": self.adversary_fraction,
            "adversary_strength": self.adversary_strength,
            "adversary_strategy": self.adversary_strategy,
            "dynamic_topology": self.dynamic_topology,
            "dynamic_rewire_interval": self.dynamic_rewire_interval,
            "dynamic_rewire_probability": self.dynamic_rewire_probability,
        }

    def snapshot(self, observed=None, lightweight=False):
        b = normalize(self.beliefs)
        kl = kl_matrix(b)
        js = js_divergence_matrix(b)
        off_diag = ~np.eye(len(b), dtype=bool)
        mean_belief = b.mean(axis=0)
        agent_entropy = entropy(b)
        decisions = np.argmax(b, axis=1)
        # Consensus = share of agents holding the modal decision.
        consensus = float(np.max(np.bincount(decisions, minlength=self.num_states)) / len(b))
        accuracy = float(np.mean(decisions == self.true_state))

        one_hot = np.zeros_like(b)
        one_hot[:, self.true_state] = 1.0
        brier = float(np.mean(np.sum((b - one_hot) ** 2, axis=1)))
        true_probability = b[:, self.true_state]
        log_loss = float(-np.mean(np.log(np.clip(true_probability, EPS, 1.0))))
        sorted_beliefs = np.sort(b, axis=1)
        confidence = float(np.mean(sorted_beliefs[:, -1]))
        margin = float(np.mean(sorted_beliefs[:, -1] - sorted_beliefs[:, -2]))

        possible = len(b) * (len(b) - 1)
        connectivity = float(self.adjacency.sum() / possible) if possible else 0.0
        steps_since_change = (
            None
            if self.last_state_change_step is None
            else self.step_count - self.last_state_change_step
        )
        recovery=self.recovery_tracker.summary()
        first=recovery["first_crossing"]; sustained=recovery["sustained"]
        return {
            "version": "8",
            "step": self.step_count,
            "true_state": self.true_state,
            "observations": [] if observed is None else [int(x) for x in observed],
            "entropy": float(agent_entropy.mean()),
            "normalized_entropy": float(agent_entropy.mean() / np.log(self.num_states)),
            "kl": float(kl[off_diag].mean()),
            "js_divergence": float(js[off_diag].mean()),
            "mutual_information": float(entropy(mean_belief) - agent_entropy.mean()),
            "connectivity": connectivity,
            "accuracy": accuracy,
            "consensus": consensus,
            "brier_score": brier,
            "log_loss": log_loss,
            "confidence": confidence,
            "belief_margin": margin,
            "confidence_accuracy_gap": confidence - accuracy,
            "true_state_probability": float(true_probability.mean()),
            "state_change_count": self.state_change_count,
            "steps_since_state_change": steps_since_change,
            "pending_recovery": recovery["pending"],
            "recovery_count": first["recovered_count"],
            "unresolved_recoveries": first["censored_count"],
            "last_recovery_steps": first["values"][-1] if first["values"] else None,
            "mean_recovery_steps": first["mean_steps_conditional"],
            "recovery": recovery,
            "calibration": None if lightweight else self.calibration_dict(),
            "graph_metrics": self._graph_metrics,
            "mean_belief": mean_belief.tolist(),
            "adversary_count": int(self.is_adversary.sum()),
            "adversary_target_state": self.adversary_target_state,
            "honest_accuracy": float(np.mean(decisions[~self.is_adversary] == self.true_state)) if (~self.is_adversary).any() else None,
            "adversary_accuracy": float(np.mean(decisions[self.is_adversary] == self.true_state)) if self.is_adversary.any() else None,
            "false_consensus_share": float(np.mean(decisions == self.adversary_target_state)) if self.adversary_target_state is not None else 0.0,
            "dynamic_rewire_count": self.dynamic_rewire_count,
            "profile_summary": {k: {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max())} for k, v in self.profiles.items()},
            "beliefs": [
                {"agent": f"A{i + 1}", "belief": row.tolist(),
                 "decision": int(decisions[i]), "confidence": float(row.max()),
                 "is_adversary": bool(self.is_adversary[i]),
                 "noise": float(self.profiles["noise"][i]),
                 "trust": float(self.profiles["trust"][i]),
                 "stubbornness": float(self.profiles["stubbornness"][i]),
                 "expertise": float(self.profiles["expertise"][i])}
                for i, row in enumerate(b)
            ],
            "kl_matrix": kl.tolist(),
            "js_matrix": js.tolist(),
            "adjacency": self.adjacency.astype(int).tolist(),
            "config": self.config_dict(),
        }


def run_trial(steps=300, calibration_burn_in=50, **kwargs):
    if not _is_int(steps) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not _is_int(calibration_burn_in) or not 0 <= calibration_burn_in < steps:
        raise ValueError("calibration_burn_in must be an integer in [0, steps)")
    model = EmergenceModel(**kwargs)
    rows = [model.step(lightweight=True) for _ in range(int(steps))]
    # Benchmark calibration excludes burn-in; live snapshot remains cumulative.
    keep_steps=int(steps)-int(calibration_burn_in)
    ind_conf=list(model._cal_confidence)[-keep_steps*model.num_agents:]
    ind_correct=list(model._cal_correct)[-keep_steps*model.num_agents:]
    pop_conf=list(model._pop_confidence)[-keep_steps:]; pop_correct=list(model._pop_correct)[-keep_steps:]
    brier_f=list(model._brier_forecasts)[-keep_steps*model.num_agents*model.num_states:]
    brier_y=list(model._brier_outcomes)[-keep_steps*model.num_agents*model.num_states:]
    decomp=brier_decomposition(brier_f,brier_y,model.calibration_bins)
    tail = rows[-min(50, len(rows)):]
    mean_recovery = rows[-1]["mean_recovery_steps"]
    return {
        "final_entropy": tail[-1]["entropy"],
        "mean_tail_entropy": float(np.mean([r["entropy"] for r in tail])),
        "mean_tail_kl": float(np.mean([r["kl"] for r in tail])),
        "mean_tail_js_divergence": float(np.mean([r["js_divergence"] for r in tail])),
        "mean_tail_accuracy": float(np.mean([r["accuracy"] for r in tail])),
        "mean_tail_consensus": float(np.mean([r["consensus"] for r in tail])),
        "mean_tail_mi": float(np.mean([r["mutual_information"] for r in tail])),
        "mean_tail_brier_score": float(np.mean([r["brier_score"] for r in tail])),
        "mean_tail_log_loss": float(np.mean([r["log_loss"] for r in tail])),
        "mean_tail_confidence": float(np.mean([r["confidence"] for r in tail])),
        "mean_tail_belief_margin": float(np.mean([r["belief_margin"] for r in tail])),
        "mean_tail_confidence_accuracy_gap": float(
            np.mean([r["confidence_accuracy_gap"] for r in tail])
        ),
        "state_change_count": rows[-1]["state_change_count"],
        "recovery_count": rows[-1]["recovery_count"],
        "unresolved_recoveries": rows[-1]["unresolved_recoveries"],
        "mean_recovery_steps": float(mean_recovery) if mean_recovery is not None else float("nan"),
        "pending_recovery": bool(rows[-1]["pending_recovery"]),
        "recovery_rate": (
            rows[-1]["recovery_count"] / rows[-1]["state_change_count"]
            if rows[-1]["state_change_count"] else float("nan")
        ),
        "sustained_recovery_count": rows[-1]["recovery"]["sustained"]["recovered_count"],
        "sustained_censored_count": rows[-1]["recovery"]["sustained"]["censored_count"],
        "sustained_recovery_rate": rows[-1]["recovery"]["sustained"]["recovery_rate"] if rows[-1]["recovery"]["sustained"]["recovery_rate"] is not None else float("nan"),
        "mean_sustained_recovery_steps": rows[-1]["recovery"]["sustained"]["mean_steps_conditional"] if rows[-1]["recovery"]["sustained"]["mean_steps_conditional"] is not None else float("nan"),
        "median_first_recovery_steps": rows[-1]["recovery"]["first_crossing"]["median_steps_conditional"] if rows[-1]["recovery"]["first_crossing"]["median_steps_conditional"] is not None else float("nan"),
        "median_sustained_recovery_steps": rows[-1]["recovery"]["sustained"]["median_steps_conditional"] if rows[-1]["recovery"]["sustained"]["median_steps_conditional"] is not None else float("nan"),
        "individual_ece": expected_calibration_error(ind_conf,ind_correct,model.calibration_bins),
        "population_ece": expected_calibration_error(pop_conf,pop_correct,model.calibration_bins),
        "calibration_count": len(ind_conf),
        "calibration_burn_in": int(calibration_burn_in),
        "brier_reliability": decomp["reliability"],
        "brier_resolution": decomp["resolution"],
        "brier_uncertainty": decomp["uncertainty"],
        "brier_binary_raw": decomp["raw_brier"],
        "brier_binary_binned": decomp["binned_brier"],
        "mean_tail_honest_accuracy": float(np.mean([r["honest_accuracy"] for r in tail if r["honest_accuracy"] is not None])) if any(r["honest_accuracy"] is not None for r in tail) else float("nan"),
        "mean_tail_false_consensus_share": float(np.mean([r["false_consensus_share"] for r in tail])),
        "adversary_count": rows[-1]["adversary_count"],
        "dynamic_rewire_count": rows[-1]["dynamic_rewire_count"],
        "graph_edge_count": rows[-1]["graph_metrics"]["edge_count"],
        "graph_degree_mean": rows[-1]["graph_metrics"]["degree_mean"],
        "graph_clustering": rows[-1]["graph_metrics"]["clustering_coefficient"],
        "graph_connected": rows[-1]["graph_metrics"]["connected"],
        "graph_mean_shortest_path": rows[-1]["graph_metrics"]["mean_shortest_path_largest_component"] if rows[-1]["graph_metrics"]["mean_shortest_path_largest_component"] is not None else float("nan"),
        "_reliability_bins": reliability_bins(ind_conf,ind_correct,model.calibration_bins),
        "_population_reliability_bins": reliability_bins(pop_conf,pop_correct,model.calibration_bins),
    }

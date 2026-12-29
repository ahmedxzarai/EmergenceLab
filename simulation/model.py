"""Real decentralized belief dynamics for EmergenceLab v6.

Hidden state -> each agent receives a noisy local observation -> agents
exchange beliefs only with graph neighbours -> log-linear Bayesian/social
update. No metric in the dashboard is sampled independently: entropy, KL,
mutual information, accuracy and consensus are computed from agent beliefs.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

EPS = 1e-12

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

    def __post_init__(self):
        if self.num_agents < 2: raise ValueError("num_agents must be >= 2")
        if self.num_states < 2: raise ValueError("num_states must be >= 2")
        if not 0 <= self.noise_level < 1: raise ValueError("noise_level must be in [0,1)")
        if not 0 <= self.coupling_alpha <= 1: raise ValueError("coupling_alpha must be in [0,1]")
        self.rng = np.random.default_rng(self.seed)
        self.step_count = 0
        self.true_state = int(self.rng.integers(self.num_states))
        # Weak, diverse priors: agents do not begin in consensus.
        self.beliefs = normalize(self.rng.dirichlet(np.ones(self.num_states) * 2.0, size=self.num_agents))
        self.adjacency = self._build_topology()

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
        elif self.topology == "isolated":
            pass
        else:
            raise ValueError(f"unknown topology: {self.topology}")
        np.fill_diagonal(a, 0)
        return a

    def _observations(self):
        """Noisy categorical observations, independently sampled per agent."""
        correct = self.rng.random(self.num_agents) >= self.noise_level
        observed = self.rng.integers(0, self.num_states, size=self.num_agents)
        observed[correct] = self.true_state
        likelihood = np.full((self.num_agents, self.num_states), self.noise_level / max(self.num_states - 1, 1))
        likelihood[np.arange(self.num_agents), observed] = 1.0 - self.noise_level
        return observed, normalize(likelihood)

    def step(self):
        if self.rng.random() < self.state_change_probability:
            choices = [s for s in range(self.num_states) if s != self.true_state]
            self.true_state = int(self.rng.choice(choices))
        observed, likelihood = self._observations()
        log_belief = np.log(normalize(self.beliefs)) + self.observation_weight * np.log(likelihood)
        if self.communication and self.adjacency.sum() > 0:
            degree = self.adjacency.sum(axis=1, keepdims=True)
            neighbour_log_mean = (self.adjacency @ np.log(normalize(self.beliefs))) / np.maximum(degree, 1)
            has_neighbour = (degree[:, 0] > 0)[:, None]
            log_belief = np.where(has_neighbour,
                                  (1 - self.coupling_alpha) * log_belief + self.coupling_alpha * neighbour_log_mean,
                                  log_belief)
        updated = normalize(np.exp(log_belief - log_belief.max(axis=1, keepdims=True)))
        # Forgetting prevents irreversible lock-in when hidden state changes.
        self.beliefs = normalize((1 - self.forgetting_rate) * updated + self.forgetting_rate / self.num_states)
        self.step_count += 1
        return self.snapshot(observed)

    def snapshot(self, observed=None):
        b = self.beliefs
        kl = kl_matrix(b)
        off_diag = kl[~np.eye(len(b), dtype=bool)]
        mean_belief = b.mean(axis=0)
        agent_entropy = entropy(b)
        consensus = float(np.mean(np.argmax(b, axis=1) == np.argmax(mean_belief)))
        accuracy = float(np.mean(np.argmax(b, axis=1) == self.true_state))
        # Graph connectivity is structural, not a random dashboard number.
        possible = len(b) * (len(b) - 1)
        connectivity = float(self.adjacency.sum() / possible) if possible else 0.0
        return {
            "step": self.step_count,
            "true_state": self.true_state,
            "observations": [] if observed is None else [int(x) for x in observed],
            "entropy": float(agent_entropy.mean()),
            "normalized_entropy": float(agent_entropy.mean() / np.log(self.num_states)),
            "kl": float(off_diag.mean()),
            "mutual_information": float(entropy(mean_belief) - agent_entropy.mean()),
            "connectivity": connectivity,
            "accuracy": accuracy,
            "consensus": consensus,
            "mean_belief": mean_belief.tolist(),
            "beliefs": [{"agent": f"A{i+1}", "belief": row.tolist()} for i, row in enumerate(b)],
            "kl_matrix": kl.tolist(),
            "adjacency": self.adjacency.astype(int).tolist(),
            "config": {
                "num_agents": self.num_agents, "num_states": self.num_states,
                "noise_level": self.noise_level, "coupling_alpha": self.coupling_alpha,
                "communication": self.communication, "topology": self.topology, "seed": self.seed,
            },
        }

def run_trial(steps=300, **kwargs):
    model = EmergenceModel(**kwargs)
    rows = [model.step() for _ in range(steps)]
    tail = rows[-50:]
    return {
        "final_entropy": tail[-1]["entropy"],
        "mean_tail_entropy": float(np.mean([r["entropy"] for r in tail])),
        "mean_tail_kl": float(np.mean([r["kl"] for r in tail])),
        "mean_tail_accuracy": float(np.mean([r["accuracy"] for r in tail])),
        "mean_tail_consensus": float(np.mean([r["consensus"] for r in tail])),
        "mean_tail_mi": float(np.mean([r["mutual_information"] for r in tail])),
    }

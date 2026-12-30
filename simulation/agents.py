"""Deterministic heterogeneous agent profiles and synthetic adversaries (v8).

Profiles are generated with RNG streams separate from the simulation RNG, so
enabling metadata never perturbs the v7.1 homogeneous trajectory. Adversaries
are a labelled synthetic simulation condition only: they broadcast belief
toward a false target state inside the model. Nothing here interacts with any
real system.
"""
from __future__ import annotations

import numpy as np

AGENT_MODES = ("homogeneous", "heterogeneous")
ADVERSARY_STRATEGIES = ("fixed_false", "rotating_false")


def build_profiles(num_agents, base_noise, mode, heterogeneity_strength, seed):
    """Return per-agent noise/trust/stubbornness/expertise arrays.

    Homogeneous mode returns exactly neutral profiles (noise=base, trust=1,
    stubbornness=0, expertise=1), preserving v7.1 behaviour. Heterogeneous
    mode draws seeded multiplicative/additive deviations scaled by
    heterogeneity_strength in [0,1]; strength 0 is also neutral.
    """
    n = int(num_agents)
    profiles = {
        "noise": np.full(n, float(base_noise)),
        "trust": np.ones(n),
        "stubbornness": np.zeros(n),
        "expertise": np.ones(n),
    }
    if mode == "homogeneous" or float(heterogeneity_strength) == 0.0:
        return profiles
    rng = np.random.default_rng((int(seed) + 0x51AB3) % 2**32)
    s = float(heterogeneity_strength)
    # Log-normal-ish multiplicative spread for noise/expertise, bounded.
    profiles["noise"] = np.clip(
        float(base_noise) * np.exp(rng.normal(0.0, 0.55 * s, size=n)), 0.01, 0.95
    )
    profiles["expertise"] = np.clip(np.exp(rng.normal(0.0, 0.45 * s, size=n)), 0.35, 2.5)
    profiles["trust"] = np.clip(1.0 + rng.normal(0.0, 0.45 * s, size=n), 0.1, 2.0)
    profiles["stubbornness"] = np.clip(rng.beta(2.0, 5.0, size=n) * s, 0.0, 0.9)
    return profiles


def select_adversaries(num_agents, fraction, seed):
    """Deterministically choose adversary indices (separate RNG stream)."""
    n = int(num_agents)
    count = int(round(float(fraction) * n))
    if count <= 0:
        return np.zeros(n, dtype=bool)
    count = min(count, n - 1) if n > 1 else 0  # always keep >=1 honest agent
    rng = np.random.default_rng((int(seed) + 0xAD7E5) % 2**32)
    mask = np.zeros(n, dtype=bool)
    mask[rng.permutation(n)[:count]] = True
    return mask


def adversary_target(true_state, num_states, strategy, step):
    """False target state: fixed offset, or rotating offset every 50 steps."""
    if strategy == "rotating_false":
        offset = 1 + (int(step) // 50) % max(num_states - 1, 1)
    else:
        offset = 1
    return int((int(true_state) + offset) % int(num_states))

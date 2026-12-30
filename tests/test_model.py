import json
import math

import numpy as np
import pytest

from simulation.model import EmergenceModel, TOPOLOGIES, js_divergence_matrix, run_trial


def test_beliefs_are_probabilities():
    m = EmergenceModel(seed=1)
    for _ in range(20):
        s = m.step()
    b = np.array([x["belief"] for x in s["beliefs"]])
    assert np.all(b >= 0)
    assert np.allclose(b.sum(axis=1), 1)


def test_reproducible_seed_including_small_world():
    a = EmergenceModel(seed=42, topology="small_world")
    b = EmergenceModel(seed=42, topology="small_world")
    assert np.array_equal(a.adjacency, b.adjacency)
    for _ in range(30):
        sa, sb = a.step(), b.step()
    assert sa["beliefs"] == sb["beliefs"]
    assert sa["state_change_count"] == sb["state_change_count"]


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_topology_adjacency_invariants(topology):
    m = EmergenceModel(seed=5, topology=topology, num_agents=9)
    a = m.adjacency
    assert a.shape == (9, 9)
    assert np.array_equal(a, a.T)
    assert np.all(np.diag(a) == 0)
    assert set(np.unique(a)) <= {0.0, 1.0}
    if topology == "isolated":
        assert a.sum() == 0
    elif topology == "complete":
        assert a.sum() == 9 * 8
    elif topology == "small_world":
        assert 0 < a.sum() < 9 * 8
        assert np.all(a.sum(axis=1) > 0)


def test_small_world_rewiring_zero_is_ring_lattice():
    m = EmergenceModel(seed=5, topology="small_world", small_world_rewiring=0.0)
    # 8 agents, degree 4 lattice -> 16 undirected edges -> adjacency sum 32.
    assert m.adjacency.sum() == 32
    assert np.all(m.adjacency.sum(axis=1) == 4)


def test_calibration_metric_bounds():
    s = EmergenceModel(seed=3).step()
    assert 0 <= s["brier_score"] <= 2
    assert s["log_loss"] >= 0
    assert 0 <= s["confidence"] <= 1
    assert 0 <= s["belief_margin"] <= 1
    assert 0 <= s["true_state_probability"] <= 1
    assert 0 <= s["js_divergence"] <= math.log(2) + 1e-9
    assert s["confidence_accuracy_gap"] == pytest.approx(
        s["confidence"] - s["accuracy"]
    )


def test_js_divergence_zero_for_identical_and_positive_for_different():
    same = np.array([[0.7, 0.3], [0.7, 0.3]])
    diff = np.array([[0.99, 0.01], [0.01, 0.99]])
    assert js_divergence_matrix(same)[0, 1] == pytest.approx(0.0, abs=1e-9)
    assert js_divergence_matrix(diff)[0, 1] > 0.5


def test_state_change_and_recovery_tracking():
    m = EmergenceModel(
        seed=11, noise_level=0.05, state_change_probability=1.0,
        topology="complete", coupling_alpha=0.5,
    )
    s = m.step()
    assert s["state_change_count"] == 1
    assert s["steps_since_state_change"] == 0
    # Next transitions supersede pending recoveries; counters stay coherent.
    for _ in range(10):
        s = m.step()
    assert s["state_change_count"] == 11
    assert s["recovery_count"] + s["unresolved_recoveries"] <= s["state_change_count"]


def test_recovery_recorded_after_single_transition():
    m = EmergenceModel(
        seed=11, noise_level=0.0, state_change_probability=1.0,
        topology="complete", coupling_alpha=0.5,
    )
    m.step()
    m.state_change_probability = 0.0
    for _ in range(30):
        s = m.step()
        if s["recovery"]["sustained"]["recovered_count"]:
            break
    assert s["recovery_count"] == 1
    assert s["mean_recovery_steps"] is not None
    assert s["pending_recovery"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_agents": 1}, {"num_agents": True}, {"num_states": 1},
        {"noise_level": 1.0}, {"noise_level": -0.1},
        {"coupling_alpha": 1.1}, {"observation_weight": 0},
        {"observation_weight": float("nan")},
        {"state_change_probability": 1.1}, {"forgetting_rate": 1.0},
        {"forgetting_rate": -0.01}, {"seed": -1}, {"seed": 1.5},
        {"topology": "mesh"}, {"communication": "yes"},
        {"small_world_degree": 3}, {"small_world_rewiring": 1.1},
    ],
)
def test_invalid_params_rejected(kwargs):
    with pytest.raises(ValueError):
        EmergenceModel(**kwargs)


def test_snapshot_json_serializable_and_complete_config():
    s = EmergenceModel(seed=9, topology="small_world").step()
    json.dumps(s)
    for key in [
        "num_agents", "num_states", "noise_level", "coupling_alpha",
        "observation_weight", "communication", "topology", "seed",
        "state_change_probability", "forgetting_rate",
        "small_world_degree", "small_world_rewiring",
    ]:
        assert key in s["config"]
    assert s["version"] == "8"


def test_communication_improves_consensus_on_average():
    comm = [
        run_trial(steps=250, seed=s, communication=True)["mean_tail_consensus"]
        for s in range(10)
    ]
    iso = [
        run_trial(steps=250, seed=s, communication=False, topology="isolated")[
            "mean_tail_consensus"
        ]
        for s in range(10)
    ]
    assert np.mean(comm) > np.mean(iso)


def test_metrics_finite():
    s = EmergenceModel(seed=3).step()
    for k in [
        "entropy", "kl", "js_divergence", "mutual_information", "accuracy",
        "consensus", "brier_score", "log_loss", "confidence", "belief_margin",
    ]:
        assert np.isfinite(s[k])


def test_observation_sampling_matches_likelihood():
    # noise=0.999: almost every observation is a wrong state, and wrong
    # observations must exclude the true state (likelihood noise/(K-1)).
    m = EmergenceModel(seed=2, num_agents=128, noise_level=0.999)
    true_hits = 0
    total = 0
    for _ in range(50):
        observed, likelihood = m._observations()
        true_hits += int(np.sum(observed == m.true_state))
        total += len(observed)
        assert np.allclose(likelihood.sum(axis=1), 1.0)
    assert true_hits / total < 0.01


def test_consensus_is_modal_decision_share():
    m = EmergenceModel(seed=2, num_agents=4, num_states=3)
    m.beliefs = np.array([
        [0.8, 0.1, 0.1],
        [0.7, 0.2, 0.1],
        [0.1, 0.8, 0.1],
        [0.2, 0.7, 0.1],
    ])
    s = m.snapshot()
    assert s["consensus"] == pytest.approx(0.5)

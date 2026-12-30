import numpy as np
import pytest
from simulation.agents import adversary_target, build_profiles, select_adversaries
from simulation.model import EmergenceModel, run_trial
from simulation.topology import dynamic_rewire

def test_homogeneous_profiles_neutral():
    p = build_profiles(8, 0.35, "homogeneous", 0.9, 3)
    assert np.allclose(p["noise"], 0.35) and np.allclose(p["trust"], 1)
    assert np.allclose(p["stubbornness"], 0) and np.allclose(p["expertise"], 1)

def test_heterogeneous_profiles_deterministic_and_bounded():
    a = build_profiles(16, 0.35, "heterogeneous", 0.8, 7)
    b = build_profiles(16, 0.35, "heterogeneous", 0.8, 7)
    for k in a:
        assert np.array_equal(a[k], b[k])
    assert a["noise"].std() > 0 and a["noise"].min() >= 0.01 and a["noise"].max() <= 0.95
    assert a["stubbornness"].max() <= 0.9 and a["expertise"].min() >= 0.35

def test_heterogeneous_model_snapshot_metadata():
    m = EmergenceModel(num_agents=16, seed=2, agent_mode="heterogeneous", heterogeneity_strength=0.8)
    s = m.step(lightweight=True)
    assert s["version"] == "8" and len(s["beliefs"]) == 16
    assert s["profile_summary"]["noise"]["std"] > 0
    assert all("trust" in b and "is_adversary" in b for b in s["beliefs"])

def test_adversary_selection_keeps_honest_agent():
    mask = select_adversaries(8, 0.5, 1)
    assert mask.sum() == 4 and (~mask).any()
    assert select_adversaries(8, 0.0, 1).sum() == 0

def test_adversary_target_false_and_rotating():
    assert adversary_target(3, 8, "fixed_false", 0) == 4
    assert adversary_target(3, 8, "rotating_false", 50) == 5
    assert adversary_target(3, 8, "rotating_false", 0) != 3

def test_adversary_broadcasts_false_belief():
    m = EmergenceModel(num_agents=16, seed=4, adversary_fraction=0.25, adversary_strength=1.0)
    s = m.step(lightweight=True)
    assert s["adversary_count"] == 4 and s["adversary_target_state"] != s["true_state"]
    adv = [b for b in s["beliefs"] if b["is_adversary"]]
    assert all(b["decision"] == s["adversary_target_state"] for b in adv)
    assert s["honest_accuracy"] is not None and s["false_consensus_share"] >= 0.25

def test_dynamic_rewire_preserves_edges_no_self_duplicate():
    m = EmergenceModel(num_agents=16, seed=5, topology="ring")
    rng = np.random.default_rng(0)
    a, rewired = dynamic_rewire(m.adjacency, 1.0, rng)
    assert a.sum() == m.adjacency.sum() and np.allclose(a, a.T)
    assert np.all(np.diag(a) == 0) and set(np.unique(a)) <= {0.0, 1.0}
    assert rewired > 0

def test_dynamic_topology_model_rewires_on_interval():
    m = EmergenceModel(num_agents=16, seed=5, dynamic_topology=True,
                       dynamic_rewire_interval=5, dynamic_rewire_probability=1.0)
    for _ in range(10):
        s = m.step(lightweight=True)
    assert s["dynamic_rewire_count"] > 0 and s["graph_metrics"]["edge_count"] == 16

def test_hybrid_mode_runs_and_differs_from_loglinear():
    a = EmergenceModel(seed=9, inference_mode="hybrid", state_change_probability=0.2)
    b = EmergenceModel(seed=9, inference_mode="log_linear", state_change_probability=0.2)
    for _ in range(20):
        sa, sb = a.step(lightweight=True), b.step(lightweight=True)
    assert sa["beliefs"][0]["belief"] != sb["beliefs"][0]["belief"]

@pytest.mark.parametrize("kw", [
    dict(agent_mode="wild"), dict(heterogeneity_strength=2),
    dict(adversary_fraction=0.9), dict(adversary_strength=-1),
    dict(adversary_strategy="sneaky"), dict(dynamic_topology="yes"),
    dict(dynamic_rewire_interval=0), dict(dynamic_rewire_probability=2),
    dict(inference_mode="exact_bayes", communication=False, forgetting_rate=0.0,
         adversary_fraction=0.25),
    dict(inference_mode="exact_bayes", communication=False, forgetting_rate=0.0,
         agent_mode="heterogeneous"),
    dict(inference_mode="exact_bayes", communication=False, forgetting_rate=0.0,
         dynamic_topology=True),
])
def test_v8_parameter_validation(kw):
    with pytest.raises(ValueError):
        EmergenceModel(**kw)

def test_apply_parameters_preserves_step_and_beliefs():
    m = EmergenceModel(seed=3)
    m.step(lightweight=True); beliefs = m.beliefs.copy()
    m.apply_parameters(agent_mode="heterogeneous", heterogeneity_strength=0.5,
                       adversary_fraction=0.25, dynamic_topology=True)
    assert m.step_count == 1 and np.array_equal(m.beliefs, beliefs)
    assert m.step(lightweight=True)["adversary_count"] == 2

def test_run_trial_v8_metrics():
    r = run_trial(steps=60, seed=1, num_agents=16, adversary_fraction=0.25,
                  agent_mode="heterogeneous", heterogeneity_strength=0.6,
                  dynamic_topology=True, dynamic_rewire_interval=10)
    assert r["adversary_count"] == 4 and r["dynamic_rewire_count"] >= 0
    assert 0 <= r["mean_tail_honest_accuracy"] <= 1
    assert 0 <= r["mean_tail_false_consensus_share"] <= 1

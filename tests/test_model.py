import numpy as np
from simulation.model import EmergenceModel, run_trial

def test_beliefs_are_probabilities():
    m = EmergenceModel(seed=1)
    for _ in range(20): s = m.step()
    b = np.array([x["belief"] for x in s["beliefs"]])
    assert np.all(b >= 0)
    assert np.allclose(b.sum(axis=1), 1)

def test_reproducible_seed():
    a, b = EmergenceModel(seed=42), EmergenceModel(seed=42)
    for _ in range(30): sa, sb = a.step(), b.step()
    assert sa["beliefs"] == sb["beliefs"]

def test_communication_improves_consensus_on_average():
    comm = [run_trial(steps=250, seed=s, communication=True)["mean_tail_consensus"] for s in range(10)]
    iso = [run_trial(steps=250, seed=s, communication=False, topology="isolated")["mean_tail_consensus"] for s in range(10)]
    assert np.mean(comm) > np.mean(iso)

def test_metrics_finite():
    s = EmergenceModel(seed=3).step()
    for k in ["entropy", "kl", "mutual_information", "accuracy", "consensus"]:
        assert np.isfinite(s[k])

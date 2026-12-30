import itertools, math
import numpy as np, pytest
from simulation.calibration import brier_decomposition, calibration_summary, expected_calibration_error, reliability_bins
from simulation.model import EmergenceModel, apply_forgetting, exact_filter_step, social_log_linear_update
from simulation.recovery import RecoveryTracker
from simulation.topology import graph_metrics, watts_strogatz_adjacency

def test_ece_known_perfect_and_overconfident():
    assert expected_calibration_error([.5,.5],[0,1],2)==pytest.approx(0)
    assert expected_calibration_error([.9,.9],[0,0],10)==pytest.approx(.9)
    assert expected_calibration_error([],[]) is None
    rows=reliability_bins([0,.1,.999,1],[0,0,1,1],10)
    assert rows[0]['count']==1 and rows[1]['count']==1 and rows[9]['count']==2
    assert rows[5]['count']==0 and rows[5]['mean_forecast'] is None

@pytest.mark.parametrize('p,y', [([1.1],[1]),([float('nan')],[1]),([.5],[2]),([.5,.6],[1])])
def test_calibration_invalid(p,y):
    with pytest.raises(ValueError): expected_calibration_error(p,y)

def test_brier_decomposition_identity_and_scope():
    rng=np.random.default_rng(1); p=rng.random(1000); y=(rng.random(1000)<p).astype(float)
    d=brier_decomposition(p,y,10)
    assert d['binned_brier']==pytest.approx(d['reliability']-d['resolution']+d['uncertainty'],abs=1e-12)
    assert 0<=d['uncertainty']<=.25

def test_individual_vs_population_calibration_distinct():
    m=EmergenceModel(seed=4)
    for _ in range(10): s=m.step()
    assert s['calibration']['individual_agent']['count']==80
    assert s['calibration']['population_mean_belief']['count']==10

@pytest.mark.parametrize('seed',range(10))
@pytest.mark.parametrize('p',[0,.1,.5,1])
def test_watts_strogatz_invariants(seed,p):
    a=watts_strogatz_adjacency(20,4,p,seed); g=graph_metrics(a)
    assert np.array_equal(a,a.T) and np.all(np.diag(a)==0) and set(np.unique(a))<={0.,1.}
    assert g['edge_count']==40 and g['degree_mean']==4
    if p==0: assert np.all(a.sum(1)==4) and g['clustering_coefficient']==pytest.approx(.5)

def test_watts_strogatz_deterministic_and_path_clustering():
    a=watts_strogatz_adjacency(50,4,.1,7); b=watts_strogatz_adjacency(50,4,.1,7)
    assert np.array_equal(a,b); g=graph_metrics(a)
    assert g['clustering_coefficient']>.2 and g['mean_shortest_path_largest_component']<10

def test_recovery_temporary_vs_sustained_and_censoring():
    r=RecoveryTracker(.75,5); r.start(10)
    for step,acc in [(10,.8),(11,.5),(12,.8),(13,.8),(14,.8),(15,.8),(16,.8)]: r.observe(step,acc)
    s=r.summary(); assert s['first_crossing']['values']==[0]; assert s['sustained']['values']==[6]
    assert s['events'][0]['sustained_start_steps']==2
    r.start(20); r.observe(20,.5); r.start(25); s=r.summary()
    assert s['first_crossing']['censored_count']==2 and s['sustained']['censored_count']==2

def test_recovery_never_and_boundary():
    r=RecoveryTracker(.75,1); r.start(0); r.observe(0,.75); assert r.summary()['sustained']['values']==[0]
    r=RecoveryTracker(.75,5); r.start(0)
    for i in range(20): r.observe(i,.74)
    s=r.summary(); assert s['sustained']['recovered_count']==0 and s['sustained']['mean_steps_conditional'] is None

def test_exact_bayes_matches_bruteforce():
    prior=np.array([[.6,.4]]); likelihoods=[np.array([[.9,.1]]),np.array([[.2,.8]]),np.array([[.9,.1]])]
    b=prior.copy()
    for lik in likelihoods: b=exact_filter_step(b,lik,.1)
    # Enumerate state paths with transition stay .9/switch .1.
    post=np.zeros(2)
    for path in itertools.product([0,1],repeat=4):
        prob=prior[0,path[0]]
        for t in range(3): prob*=(.9 if path[t+1]==path[t] else .1)*likelihoods[t][0,path[t+1]]
        post[path[-1]]+=prob
    assert b[0]==pytest.approx(post/post.sum())

def test_exact_mode_constraints_and_social_forgetting_helpers():
    with pytest.raises(ValueError): EmergenceModel(inference_mode='exact_bayes',communication=True,forgetting_rate=0)
    with pytest.raises(ValueError): EmergenceModel(inference_mode='exact_bayes',communication=False,forgetting_rate=.01)
    prior=np.log([[.8,.2],[.2,.8]]); local=prior.copy(); adj=np.array([[0.,1.],[1.,0.]])
    out=social_log_linear_update(prior,local,adj,.5); assert out[0]==pytest.approx((prior[0]+prior[1])/2)
    assert apply_forgetting([[1.,0.]],.1)[0]==pytest.approx([.95,.05])

def test_bayesian_observation_update_isolated_no_forgetting():
    m=EmergenceModel(seed=1,communication=False,forgetting_rate=0,noise_level=.2)
    before=m.beliefs.copy(); s=m.step(); obs=s['observations']
    lik=np.full_like(before,.2/7); lik[np.arange(len(obs)),obs]=.8
    expected=before*lik; expected/=expected.sum(1,keepdims=True)
    assert m.beliefs==pytest.approx(expected)

def test_trainer_lifecycle_and_control(tmp_path,monkeypatch):
    import simulation.trainer as tr
    monkeypatch.setattr(tr,"LIVE_JSON",str(tmp_path/"live.json")); monkeypatch.setattr(tr,"CONTROL_JSON",str(tmp_path/"control.json"))
    trainer=tr.Trainer(model=EmergenceModel(seed=1),step_delay=0)
    data=trainer.publish_once(); assert data["version"]=="8" and (tmp_path/"live.json").exists()
    (tmp_path/"control.json").write_text('{"topology":"isolated","noise_level":0.2,"coupling_alpha":0.3,"communication":false,"reset":true,"seed":42,"inference_mode":"exact_bayes"}')
    data=trainer.publish_once(); assert data["config"]["inference_mode"]=="exact_bayes"

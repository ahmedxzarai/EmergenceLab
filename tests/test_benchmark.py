from experiments.benchmark import bootstrap_ci, conditions, paired_effect, summarize

def test_bootstrap_and_summary_run_level():
    lo,hi=bootstrap_ci([1,2,3,4]); assert lo<2.5<hi
    s=summarize([1,2,3]); assert s['n']==3 and s['median']==2 and s['ci95_low']<=2<=s['ci95_high']

def test_conditions_design_no_explosion():
    c=conditions(20,20,20); assert len(c)==49
    assert sum(x[1]=='core' for x in c)==15 and sum(x[1]=='phase' for x in c)==20

def test_paired_effect():
    rows=[{'condition':'core_isolated_noise0.35','noise_level':.35,'seed':i,'x':1.0} for i in range(3)]+[{'condition':'core_ring_noise0.35','noise_level':.35,'seed':i,'x':1.5} for i in range(3)]
    e=paired_effect(rows,'core_ring_noise0.35','core_isolated_noise0.35','x')
    assert e['paired_n']==3 and e['mean_difference']==.5

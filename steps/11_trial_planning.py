"""Recompute projected risks, 80%/90% sample sizes and 30,000-trial Monte Carlo results."""
from pathlib import Path
import sys,os
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'replay/原分析代码/试验规划'))
from run_scenarios import group_size, rejection_rate, wilson, Scenario, SEED
data=root/'inputs'
out=Path(os.getenv('AKI_REPLAY_OUTPUT',root/'outputs'))/'trial'
out.mkdir(exist_ok=True,parents=True)
p0=12/482
lo,hi=wilson(12,482)
baselines=dict(half_observed_risk=p0/2,wilson_lower=lo,observed_risk=p0,wilson_upper=hi,double_observed_risk=p0*2)
grid=pd.read_csv(data/'SCENARIOS.csv')
for i,r in grid.iterrows():
    p=baselines[r.baseline_scenario]
    treated=Scenario(r.baseline_scenario,p,r.external_OR,r.realised_effect_fraction).treatment
    np.testing.assert_allclose([p,treated],[r.usual_care_risk,r.bundle_risk],atol=5.1e-8,rtol=0)
    for power,column in [(.8,'n_total_80pct'),(.9,'n_total_90pct')]:
        n=group_size(p,treated,power)
        assert (n is None and pd.isna(r[column])) or (n is not None and 2*n==r[column])
    grid.loc[i,'recomputed_treated_risk']=treated
grid.to_csv(out/'sample_size_grid.csv',index=False)
alt=pd.read_csv(data/'EFFECT_SOURCE_SENSITIVITY.csv')
for i,r in alt.iterrows():
    risk=Scenario('observed',p0,r.odds_ratio,r.realised_effect_fraction).treatment
    n=group_size(p0,risk,.8)
    np.testing.assert_allclose(risk,r.simulated_intervention_risk,atol=5.1e-8,rtol=0)
    assert (n is None and pd.isna(r.total_randomised_for_80pct_power)) or (n is not None and 2*n==r.total_randomised_for_80pct_power)
    alt.loc[i,'recomputed_intervention_risk']=risk
alt.to_csv(out/'effect_sensitivity.csv',index=False)
treated=Scenario('observed',p0,.57,1).treatment
rng=np.random.default_rng(SEED)
expected=pd.read_csv(data/'POWER_SIMULATION.csv')
actual=[]
for row in expected.itertuples():
    n=int(row.trial_total_n)//2
    power,delta=rejection_rate(n,p0,treated,rng)
    null,_=rejection_rate(n,p0,p0,rng)
    np.testing.assert_allclose([power,delta,null],[row.estimated_power,row.simulated_mean_absolute_reduction,row.null_rejection_rate],atol=5.1e-7,rtol=0)
    actual.append([2*n,30000,power,delta,null])
pd.DataFrame(actual,columns=expected.columns).to_csv(out/'simulated_power.csv',index=False)
print('Verified all sample-size scenarios and simulated power rows.')

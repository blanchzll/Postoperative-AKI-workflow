from pathlib import Path
from itertools import combinations
import sys,json,hashlib,math
import numpy as np
import pandas as pd
import argparse
parser=argparse.ArgumentParser(description="Evaluate the 600 supplementary records using the frozen score files.")
parser.add_argument("trial",type=Path,help="Authorised trial_v1 folder, with candidate.csv in its parent")
parser.add_argument("output",type=Path,help="New directory for results")
args=parser.parse_args()
trial=args.trial.resolve()
out=args.output.resolve()
out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(Path(__file__).resolve().parent/"lib"))
from evaluation_stats import FixedRisk,calibration
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(p,manifest):
 for name,h in manifest.items():assert digest(p/name)==h,name
verify(trial,json.loads((trial/'RUN_RECEIPT.json').read_text())['files'])
der=trial/'creatinine_reclassification_v1'
receipt=json.loads((der/'receipt.json').read_text())
verify(der,receipt['artifacts'])
raw=trial.parent/'candidate.csv'
assert digest(raw)==receipt['input_sha256']
df=pd.read_csv(raw,encoding='utf-8-sig')
pred=pd.read_csv(trial/'private_scores_by_file_row.csv',float_precision='round_trip')
label=pd.read_csv(der/'private_endpoint_derivation.csv')
assert np.array_equal(pred.zero_based_file_row+2,label.csv_line) and len(df)==len(label)
assert np.array_equal(label.original_aki,df.PostopAKI)
paired=pred.geography_endop38.notna().to_numpy()
assert np.array_equal(paired,pred.temporal_endop38.notna()) and paired.sum()==173
y=label.composite_aki.to_numpy()[paired]
s=(label.composite_stage.to_numpy()[paired]>=2).astype(int)
records=label.csv_line.to_numpy()[paired]
groups=df.SyntheticID.to_numpy()[paired]
n=len(y)
rng=np.random.default_rng(20261017)
draw=rng.multinomial(n,np.full(n,1/n),size=2000)
weights=np.vstack([np.ones(n,dtype=int),draw]); fractions=np.arange(5,31)/100
def stat(v):
 v=np.array(v,float);lo,hi=np.nanpercentile(v[1:],[2.5,97.5]);return dict(estimate=v[0],lower95=lo,upper95=hi)
def minimum(order,counts,target):
 if not target:return 0
 return int(np.flatnonzero(np.cumsum(np.repeat(y[order],counts[order]))>=target)[0]+1)
points=[];contrasts=[];eq=[];curves=[];cal=[];dca=[]
for branch in ('geography','temporal'):
 routes=['nine','full27','endop38'];m={r:FixedRisk(y,pred.loc[paired,branch+'_'+r].to_numpy(),groups,records) for r in routes}
 arr={};inc={};severe={}
 for r,f in m.items():
  score=[f.capacity(.2,w) for w in weights]
  srev=np.array([f.review_counts(.2,w)@s for w in weights])
  v={k:np.array([x[k] for x in score],float) for k in ['AUROC','AP','Brier','observed_expected','sensitivity','PPV','captured_n','captured_per1000']}
  v['stage23_captured_n']=srev
  for k,vals in v.items():points.append(dict(branch=branch,model=r,metric=k,**stat(vals)))
  arr[r]=v;inc[r]=f.review_counts(.2).astype(bool)
  cal.append(dict(branch=branch,model=r,**calibration(y,f.p)))
  for t in [.01,.02,.03,.05,.075,.1,.15,.2]:
   mask=f.p>=t;nb=((mask@y)-(mask@(1-y))*t/(1-t))/n
   dca.append(dict(branch=branch,model=r,risk_threshold=t,flagged_n=int(mask.sum()),net_benefit=nb,all_net_benefit=y.mean()-(1-y.mean())*t/(1-t),none_net_benefit=0))
  # Vectorized weighted ranking reproduces the frozen review-count rule for all capacities.
  order=f.order;sortedw=weights[:,order];before=np.cumsum(sortedw,axis=1)-sortedw
  curve=np.column_stack([np.clip(math.ceil(n*float(cap))-before,0,sortedw)@y[order] for cap in fractions])
  assert np.array_equal(curve[:,15],v['captured_n'])
  severe[r]=curve
 for a,b in combinations(routes,2):
  entered=inc[b]&~inc[a];left=inc[a]&~inc[b]
  for k in arr[a]:
   contrasts.append(dict(branch=branch,comparison=b+'-'+a,metric=k,entered=int(entered.sum()),left=int(left.sum()),events_entered=int(entered@y),events_left=int(left@y),stage23_entered=int(entered@s),stage23_left=int(left@s),**stat(arr[b][k]-arr[a][k])))
  d=severe[b]-severe[a];sd=d[1:].std(axis=0,ddof=1);valid=sd>0
  critical=np.quantile(np.max(np.abs((d[1:,valid]-d[0,valid])/sd[valid]),axis=1),.95) if valid.any() else 0
  for j,cap in enumerate(fractions):
   curves.append(dict(branch=branch,comparison=b+'-'+a,capacity=cap,selected_n=math.ceil(n*float(cap)),**stat(d[:,j]),sim_lower=d[0,j]-critical*sd[j],sim_upper=d[0,j]+critical*sd[j]))
 base=arr['full27']['captured_n'];required=np.array([minimum(m['endop38'].order,w,int(target)) for w,target in zip(weights,base)])
 eq.append(dict(branch=branch,reference_n=math.ceil(n*.20),reference_capture=int(base[0]),needed_n=int(required[0]),**stat(required-math.ceil(n*.20))))
for name,results in [('performance',points),('paired_contrasts',contrasts),('calibration',cal),('decision_curve',dca),('capacity_5_to_30',curves),('matched_yield',eq)]:
 pd.DataFrame(results).to_csv(out/(name+'.csv'),index=False)
check=pd.read_csv(der/'paired_differences.csv').query("scope=='paired' and definition=='recorded_or_ratio'")
for _,row in check.iterrows():
 x=next(x for x in contrasts if x['branch']==row.branch and x['comparison']==row.comparison and x['metric']=='captured_n')
 np.testing.assert_allclose([x['estimate'],x['lower95'],x['upper95']],[row.aki_delta,row.lo,row.hi])
print(pd.DataFrame(points).query("metric in ['AUROC','captured_n','stage23_captured_n','observed_expected']").to_string(index=False))
print(pd.DataFrame(eq).to_string(index=False))
print(pd.DataFrame(contrasts).query("metric=='captured_n'").to_string(index=False))
(out/'analysis_receipt.json').write_text(json.dumps(dict(status='completed provisional file-level evaluation; independent clinical validation unverified',n=n,aki=int(y.sum()),stage23=int(s.sum()),models_refit=False,bootstrap='2000 paired row resamples, intervals conditional on fixed predictions and analyzed rows. Patient clustering unknown.',files={p.name:digest(p) for p in sorted(out.glob('*.csv'))},script_sha=digest(Path(__file__))),indent=2))

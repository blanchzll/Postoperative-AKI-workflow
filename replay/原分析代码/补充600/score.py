from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

out=Path(__file__).resolve().parent
project=out.parents[2]
run=project/'correction_runs/full_data_20261025_postslot'
sys.path.insert(0,str(run/'work/formal_evaluation_20261023_v1'))
from clinical import source, FixedRisk
from common import MODELS, sha, read, atomic, mem

path=out.parent/'candidate.csv'
assert sha(path)=='dae4cc5cfa9260f230070ea61c1b7c34686cf62c4236baa194ddf71d279ee95f'
alias={'TumorSite':'GastricColorectal','TumorGroup':'Gastrocolorectal','ASA':'ASAGrade','Sex':'Gender'}
table=pd.read_csv(path,dtype='string',encoding='utf-8-sig')
stage_spec=source.source_spec('endop')
frame=pd.DataFrame(index=table.index)
issues={}
for k in stage_spec['num']+stage_spec['cat']:
    original=table[alias.get(k,k)]
    if k in stage_spec['cat']:
        valid=original.isin(stage_spec['cat_levels'][k])
        issues[k]=original[original.notna() & ~valid].value_counts().to_dict()
        frame[k]=original.where(valid)
    else:
        frame[k]=pd.to_numeric(original,errors='coerce').astype(float)
        issues[k]=int((frame[k].isna() & original.notna()).sum())
paired=frame.OperationTime.gt(0) & frame[['IntraopBloodLoss','IntraopFluid','IntraopVasoactive']].notna().all(axis=1)
ids=table.SyntheticID.astype(str)
rows=table.index.to_numpy()+2
case_keys=(ids+'|'+pd.Series(rows).astype(str)).tolist()
scope='Exploratory file-level scoring only. Author reports real hospital export and template flag error. Independent clinical provenance and coding not documented. No duplicate search.'
atomic(out/'assumptions_before_scoring.json',dict(scope=scope,input_sha=sha(path),alias=alias,
    numeric_units='Assume original frozen dictionary units; hospital dictionary not supplied',
    category_handling='Exact frozen code levels. Unrecognized code -> missing for this provisional run.',unmapped=issues,
    study_unit='file row; original hospital patient grouping unavailable',paired_n=int(paired.sum()),
    prespecified_fraction=.20,resamples=2000,seed=20261017,mem_available=mem(),scores_viewed=False))
expected=read(project/'writing_runs/eclinicalmedicine_20261125/revision_evidence_20261125/external/FROZEN_SCORER_VERIFICATION.json')
accept=read(MODELS/'STAGE_MODEL_LOCK_ACCEPTANCE.json')
assert accept['final_model_locked'] and accept['status']=='PASS'
refs={r['sha256']:r for r in accept['models']}
scores={}
for rec in expected['routes']:
    route,line=rec['route'],rec['evaluation']
    ref=refs[rec['model_lock_sha256']]
    assert sha(ref['path'])==ref['sha256']
    lock=read(ref['path'])
    assert sha(source.__file__)==lock['inference_code_sha256'] and rec['input_columns']==lock['input_columns']
    mask=paired.to_numpy() if route=='endop38' else np.ones(len(frame),dtype=bool)
    with threadpool_limits(limits=1):
        raw,p=source.route_prediction(lock,frame.loc[mask,lock['input_columns']],np.array(case_keys)[mask].tolist())
    assert np.isfinite(p).all() and np.all((0<=p)&(p<=1))
    values=np.full(len(frame),np.nan)
    values[mask]=p
    scores[line,route]=values
    print(line,route,len(p),flush=True)
assert len(scores)==6
pd.DataFrame({f'{i}_{r}':v for (i,r),v in scores.items()}).to_csv(out/'private_scores_by_file_row.csv',index_label='zero_based_file_row')
y=pd.to_numeric(table.PostopAKI).to_numpy(dtype=int)
sev=(pd.to_numeric(table.AKIStage)>=2).to_numpy(dtype=int)
points=[];differences=[]
for label,mask,routes in [('preop',np.ones(len(frame),dtype=bool),['nine','full27']),('paired',paired.to_numpy(),['nine','full27','endop38'])]:
    for line in ('geography','temporal'):
        f={r:FixedRisk(y[mask],scores[line,r][mask],ids[mask],rows[mask]) for r in routes}
        sel={r:f[r].review_counts(.2).astype(bool) for r in routes}
        for r in routes:
            points.append(dict(sample=label,branch=line,model=r,severe_n=int(sev[mask].sum()),severe_captured=int(sel[r]@sev[mask]),**f[r].capacity(.2)))
        n=int(mask.sum())
        rng=np.random.default_rng(20261017)
        draws=rng.multinomial(n,np.full(n,1/n),size=2000)
        for a,b in zip(routes,routes[1:]):
            plus=sel[b]&~sel[a];minus=sel[a]&~sel[b]
            dif=np.array([(f[b].review_counts(.2,w)-f[a].review_counts(.2,w))@y[mask] for w in draws])
            lo,hi=np.quantile(dif,[.025,.975])
            differences.append(dict(sample=label,branch=line,comparison=b+' minus '+a,n=n,entered=int(plus.sum()),left=int(minus.sum()),
                aki_entered=int(plus@y[mask]),aki_left=int(minus@y[mask]),severe_entered=int(plus@sev[mask]),severe_left=int(minus@sev[mask]),
                capture_difference=int(plus@y[mask]-minus@y[mask]),lo_row_bootstrap=float(lo),hi_row_bootstrap=float(hi)))
pd.DataFrame(points).to_csv(out/'exploratory_points.csv',index=False)
pd.DataFrame(differences).to_csv(out/'exploratory_paired_differences.csv',index=False)
atomic(out/'RUN_RECEIPT.json',dict(scope=scope,scoring_routes=6,fitting_performed=False,
 files={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.suffix in {'.csv','.json','.py'}},uncertainty='Paired row bootstrap, conditional on frozen models. Patient clustering cannot be verified.'))

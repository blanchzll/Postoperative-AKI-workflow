from pathlib import Path
import csv,json,math,hashlib,sys
import numpy as np
out=Path(__file__).resolve().parent
p=out.parent
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def val(s):return float(s) if s.strip() else None
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for fn,h in json.loads((p/'RUN_RECEIPT.json').read_text())['files'].items():assert sha(p/fn)==h
raw=p.parent/'candidate.csv'
assert sha(raw)==json.loads((p/'assumptions_before_scoring.json').read_text())['input_sha']
rows=read(raw);pr=read(p/'private_scores_by_file_row.csv')
assert len(rows)==len(pr)==600
assert all(int(r['zero_based_file_row'])==i for i,r in enumerate(pr))
run=p.parents[2]/'correction_runs/full_data_20261025_postslot'
sys.path.insert(0,str(run/'work/final_evaluation_engine_20261022_v1'))
from fixed_prediction_metrics import FixedRisk
updated=[]
for i,r in enumerate(rows):
    base=val(r['PreopCr'])
    postop=[v for c in ['PostopPOD1_Cr','PostopPOD2_POD3_Cr'] if (v:=val(r[c])) is not None]
    ratio=max(postop)/base if postop and base and base>0 else None
    ratio_stage=(int(ratio>=1.5)+int(ratio>=2)+int(ratio>=3)) if ratio is not None else None
    y=int(r['PostopAKI']);stage=int(r['AKIStage'])
    assert bool(y)==bool(stage)
    newstage=max(stage,ratio_stage or 0)
    updated.append(dict(csv_line=i+2,original_aki=y,original_stage=stage,peak_to_baseline=ratio,ratio_stage=ratio_stage,
                 composite_aki=int(newstage>0),composite_stage=newstage))
save('private_endpoint_derivation.csv',updated)
points=[];contrasts=[]
for scope,ix,routes in [('preop',np.arange(600),['nine','full27']),('paired',np.array([i for i,r in enumerate(pr) if r['geography_endop38']]),['nine','full27','endop38'])]:
    for definition,field in [('recorded','original_stage'),('recorded_or_ratio','composite_stage'),('ratio_alone','ratio_stage')]:
        stage=np.array([updated[i][field] if updated[i][field] is not None else -1 for i in ix])
        for branch in ['geography','temporal']:
            risks={r:FixedRisk(np.maximum(stage,0)>0,[float(pr[i][branch+'_'+r]) for i in ix],[rows[i]['SyntheticID'] for i in ix],ix+2) for r in routes}
            selected={r:f.review_counts(.2) for r,f in risks.items()}
            for r,s in selected.items():
                points.append(dict(scope=scope,definition=definition,branch=branch,model=r,n=len(ix),assessable=int((stage>=0).sum()),known_aki=int((stage>0).sum()),known_stage23=int((stage>=2).sum()),selected=int(s.sum()),unknown_selected=int(s@(stage<0)),aki_captured=int(s@(stage>0)),stage23_captured=int(s@(stage>=2))))
            for a,b in zip(routes,routes[1:]):
                delta=selected[b]-selected[a]
                row=dict(scope=scope,definition=definition,branch=branch,comparison=b+'-'+a,entered_aki=int((delta>0)@(stage>0).astype(int)),left_aki=int((delta<0)@(stage>0).astype(int)),aki_delta=int(delta@(stage>0)),stage23_delta=int(delta@(stage>=2)),lo='',hi='')
                if definition=='recorded_or_ratio':
                    rng=np.random.default_rng(20261017)
                    draws=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=2000)
                    diff=[(risks[b].review_counts(.2,w)-risks[a].review_counts(.2,w))@(stage>0) for w in draws]
                    row['lo'],row['hi']=np.quantile(diff,[.025,.975])
                contrasts.append(row)
save('capture.csv',points);save('paired_differences.csv',contrasts)
from collections import Counter
stats=dict(stage_transitions={f'{a}->{b}':n for (a,b),n in Counter((r['original_stage'],r['composite_stage']) for r in updated).items()},qualification='File-level, source reported by author; a derived creatinine-ratio endpoint, no chart adjudication. A missing ratio does not overturn the existing label. For ratio-only analysis unavailable outcomes stay unknown; capacity and lists are unchanged.',ratio_definition='Maximum available POD1/POD2-3 serum creatinine divided by preoperative baseline; ratios >=1.5, >=2, >=3, no urine output or absolute increment rule added.',input_sha256=sha(raw))
print(stats['stage_transitions'])
for r in points:
 if r['scope']=='paired' and r['model']=='endop38':print(r)
for r in contrasts:
 if r['definition']=='recorded_or_ratio':print(r)
(out/'receipt.json').write_text(json.dumps({**stats,'artifacts':{f:sha(out/f) for f in ['recalculate.py','capture.csv','paired_differences.csv','private_endpoint_derivation.csv']}},indent=2))

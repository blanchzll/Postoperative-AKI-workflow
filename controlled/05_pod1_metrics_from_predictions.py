"""Recompute 110 development-fold metrics and 22 final evaluation metrics from frozen predictions."""
from pathlib import Path
import json,csv,io,hashlib,argparse
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('fit',type=Path,help='POD1 fixed-update directory with TASKS.json and tasks/000..131')
parser.add_argument('output',type=Path,help='Output CSV (aggregate metrics only)')
args=parser.parse_args()
fit=args.fit
def js(p):return json.loads(p.read_text())
def rows(p):return list(csv.DictReader(io.StringIO(p.read_text(encoding='utf-8-sig'))))
def digest(b):return hashlib.sha256(b).hexdigest()
def as_csv(data):
 s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(data[0]));w.writeheader();w.writerows(data);return s.getvalue().encode('utf-8-sig')
tasks=js(fit/'TASKS.json')
config=[];fold=[];check={}
for i,t in enumerate(tasks):
 loc=fit/'tasks'/f'{i:03d}'; fn=loc/'PRIVATE_PREDICTIONS.csv'
 receipt=js(loc/'COMPLETE.json');assert digest(fn.read_bytes())==receipt['files'][fn.name]
 pr=rows(fn);y=[int(float(r['y'])) for r in pr];probs=[float(r['prob_calibrated']) for r in pr]
 ids={k:t[k] for k in ['line','branch','family','scope','role']}
 config.append(dict(task=i,**ids,train_n=len(t['train_rows']),test_n=len(y),parameters=json.dumps(t['parameters'],sort_keys=True),**js(loc/'THRESHOLDS.json')))
 rec=dict(**ids,n=len(y),events=sum(y),AUROC=(roc_auc_score(y,probs) if len(set(y))==2 else None),AP=(average_precision_score(y,probs) if sum(y) else None),Brier=brier_score_loss(y,probs))
 if t['role']=='final':check[(t['line']+('_matched' if t['branch'].startswith('matched') else '_all'),t['branch']+'__'+t['family'])]=rec
 else:fold.append(rec)
allpts=rows(root/'aggregate/POD1/evaluation/ALL_POINT_ESTIMATES.csv')
assert len(check)==len(allpts)==22 and len(config)==132 and len(fold)==110
for r in allpts:
 c=check[(r['context'],r['model'])]
 for k in ('n','events','AUROC','AP','Brier'): assert abs(float(r[k])-c[k])<1e-10
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_bytes(as_csv(fold))
print('Verified 22 final models and wrote 110 development-fold metrics.')

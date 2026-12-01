"""Engineering timing and numeric qualification, no clinical-score selection."""
from pathlib import Path
import sys,json,os,time,resource,subprocess
root=Path(__file__).resolve().parents[2]
out=root/"outputs/ensemble_speedup_20261021_v2";e=root/"outputs/ensemble_calibration_20261020_v1"
man=json.loads((e/"SCOPE_MANIFEST.json").read_text())
chosen=None
for s in man["scopes"]:
 if s["level"]!=3 or s["cohort"]!="preop":continue
 d=Path(s["output"])/"search_v2"/s["line"]/s["cohort"]/"preop/selected/outer_0/RF"
 if (d/"COMPLETE.json").exists():chosen=(s,d);break
assert chosen
s,d=chosen
os.environ.update(AKI_SCOPE_OUT=s["output"],AKI_SCOPE_INPUT=s["input"])
sys.path.insert(0,str(root/"work/ensemble_calibration_20261020_v1"))
from core import atomic,sha
from model_engine import StudyEngine,one_fit
import numpy as np
receipt=json.loads((d/"COMPLETE.json").read_text())
t=json.loads((d/"ENGINE_REQUEST.json").read_text());params=receipt["selected"]["params"]
data=StudyEngine(t,1).fold_data(params)[0]
tx,tm,vx,vm,sp,_=data
results=[];reference=None
for threads in [1,4,2,8,1]:
 begin=time.monotonic()
 model,p,w,f=one_fit(tx,tm,vx,sp,"RF",params,threads)
 sec=time.monotonic()-begin
 if reference is None:reference=p.copy()
 diff=float(np.max(np.abs(reference-p)))
 np.testing.assert_allclose(reference,p,rtol=1e-12,atol=1e-12)
 results.append({"threads":threads,"seconds":sec,"max_abs_prediction_difference":diff})
 del model
atomic(out/"THREAD_BENCHMARK.json",{"status":"PASS_RF_predictions_within1e-12","source_receipt":str(d/"COMPLETE.json"),"source_sha256":sha(d/"COMPLETE.json"),"n_train":len(tx),"n_held":len(vx),"params":params,"results":results,
 "clinical_selection_scores_not_computed":True,"not_universal_backend_benchmark":True,"peak_RSS_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
print(json.dumps(results),flush=True)

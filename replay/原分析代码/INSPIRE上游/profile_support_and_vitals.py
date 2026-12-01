"""Source/clock coverage only; no AKI labels or fluid totals."""
from pathlib import Path
import json,hashlib,os,time,resource
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/public_eligibility_refinement_20261022_v1"
SOURCE=Path("/restricted/physionet.org/files/inspire/1.4.2")
LABELS=["ebl","ns","hs","psa","hns","d5w","ds","hes","rbc","ffp","eph","phe","epii","nepi","dopai","dobui","vaso"]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def atomic(p,x):
 tmp=Path(str(p)+".tmp")
 with tmp.open("w") as f:json.dump(x,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
 os.chmod(tmp,0o600);os.replace(tmp,p)
def support_flags(times,values,start,end,exit_time):
 t=np.asarray(times,float);v=np.asarray(values,float)
 finite=np.isfinite(t)&np.isfinite(v)
 return {"recorded_prior_positive":bool(((t<=end)&(v==1)&finite).any()),
 "post_window_any_record":bool(((t>end)&(t<=exit_time)&finite).any()),
 "post_window_positive":bool(((t>end)&(t<=exit_time)&(v==1)&finite).any())}
def main():
 start=time.time()
 if (OUT/"SUPPORT_VITAL_COVERAGE.json").exists():raise RuntimeError("Coverage already exists; verify and reuse")
 x=pd.read_csv(OUT/"PRIVATE_FIRST_OPERATION_PROFILE.csv")
 assert x.subject_id.is_unique and x.op_id.is_unique
 x=x.reset_index(drop=True);x["pos"]=np.arange(len(x))
 x["window_end"]=np.minimum(x.opend_time+7*24*60,x.discharge_time)
 death=pd.to_numeric(x.inhosp_death_time,errors="coerce")
 x["window_end"]=np.where(death.ge(x.opend_time)&death.lt(x.window_end),death,x.window_end)
 manifest={n:h for h,n in (line.split(maxsplit=1) for line in (SOURCE/"SHA256SUMS.txt").read_text().splitlines())}
 verified={}
 for name in ["ward_vitals.csv.gz","vitals.csv.gz"]:
  verified[name]=sha(SOURCE/name)
  assert verified[name]==manifest[name],name
 n=len(x);by_subject=x.set_index("subject_id");by_op=x.set_index("op_id")
 prior=np.zeros(n,bool);post_record=np.zeros(n,bool);post_positive=np.zeros(n,bool);urine_record=np.zeros(n,bool)
 ward_rows=0
 for q in pd.read_csv(SOURCE/"ward_vitals.csv.gz",chunksize=200000):
  ward_rows+=len(q)
  q=q[q.subject_id.isin(by_subject.index)&q.item_name.isin(["crrt","uo"])]
  if not len(q):continue
  q=q.join(by_subject[["opend_time","window_end","pos"]],on="subject_id",validate="many_to_one")
  t=pd.to_numeric(q.chart_time,errors="coerce");v=pd.to_numeric(q.value,errors="coerce")
  finite=np.isfinite(t)&np.isfinite(v);window=t.gt(q.opend_time)&t.le(q.window_end)&finite
  for dest,mask in [(prior,q.item_name.eq("crrt")&t.le(q.opend_time)&v.eq(1)&finite),
   (post_record,q.item_name.eq("crrt")&window),(post_positive,q.item_name.eq("crrt")&window&v.eq(1)),
   (urine_record,q.item_name.eq("uo")&window)]:
   dest[q.loc[mask,"pos"].to_numpy(int)]=True
 coverage={lab:{"within_operation":np.zeros(n,bool),"within_OR_stay":np.zeros(n,bool),
   "positive_within_operation":np.zeros(n,bool),"after_operation_before_OR_exit":np.zeros(n,bool)} for lab in LABELS}
 vital_rows=0;subject_mismatch=0
 for q in pd.read_csv(SOURCE/"vitals.csv.gz",chunksize=200000):
  vital_rows+=len(q);q=q[q.op_id.isin(by_op.index)&q.item_name.isin(LABELS)]
  if not len(q):continue
  q=q.join(by_op[["subject_id","opstart_time","opend_time","orin_time","orout_time","pos"]].rename(columns={"subject_id":"expected_subject"}),on="op_id",validate="many_to_one")
  subject_mismatch+=int(q.subject_id.ne(q.expected_subject).sum());q=q[q.subject_id.eq(q.expected_subject)]
  t=pd.to_numeric(q.chart_time,errors="coerce");v=pd.to_numeric(q.value,errors="coerce")
  finite=np.isfinite(t)&np.isfinite(v)
  masks={"within_operation":t.ge(q.opstart_time)&t.le(q.opend_time)&finite,
   "within_OR_stay":t.ge(q.orin_time)&t.le(q.orout_time)&finite,
   "positive_within_operation":t.ge(q.opstart_time)&t.le(q.opend_time)&v.gt(0)&finite,
   "after_operation_before_OR_exit":t.gt(q.opend_time)&t.le(q.orout_time)&finite}
  for label in q.item_name.unique():
   which=q.item_name.eq(label)
   for key,mask in masks.items():coverage[label][key][q.loc[which&mask,"pos"].to_numpy(int)]=True
 private=x[["op_id","subject_id"]].copy()
 private["recorded_prior_RRT_positive"]=prior;private["post_window_RRT_recorded"]=post_record
 private["post_window_RRT_positive"]=post_positive;private["post_window_urine_recorded"]=urine_record
 private.to_csv(OUT/"PRIVATE_RENAL_SUPPORT_COVERAGE.csv",index=False)
 pd.DataFrame([{"label":l,**{key:int(v.sum()) for key,v in vals.items()}} for l,vals in coverage.items()]).to_csv(OUT/"VITAL_FIELD_COVERAGE.csv",index=False)
 assert not subject_mismatch,"Patient-operation mismatch in source"
 r={"status":"PASS_recording_and_clock_coverage_only","patients":n,
  "recorded_prior_RRT_positive":int(prior.sum()),"post_window_RRT_any_record":int(post_record.sum()),
  "post_window_RRT_positive":int(post_positive.sum()),
  "post_RRT_positive_without_observed_prior_positive":int((post_positive&~prior).sum()),
  "post_window_urine_recorded":int(urine_record.sum()),"ward_rows_scanned":ward_rows,"vital_rows_scanned":vital_rows,
  "source_sha256":verified,"subject_operation_mismatches":subject_mismatch,
  "assumptions":["No prior recorded positive is not proof of no chronic dialysis.",
  "RRT timing reflects source device recording, not adjudicated acute indication.",
  "Urine volume records do not supply continuous hourly oliguria duration.",
  "Infused/transfused volumes require cumulative/increment semantics and units before computing totals."],
  "AKI_labels_computed":False,"model_scores_computed":False,"elapsed_seconds":time.time()-start,
  "peak_RSS_MiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
  "files":{f:sha(OUT/f) for f in ["PRIVATE_RENAL_SUPPORT_COVERAGE.csv","VITAL_FIELD_COVERAGE.csv"]}}
 atomic(OUT/"SUPPORT_VITAL_COVERAGE.json",r);print(json.dumps(r))
if __name__=="__main__":main()

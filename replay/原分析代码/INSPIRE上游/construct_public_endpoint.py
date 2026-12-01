"""Execute a pre-locked public endpoint rule. No model scoring, no outcome imputation."""
from pathlib import Path
import json,hashlib,os,time,resource
import numpy as np
import pandas as pd
from creatinine_endpoint import derive_endpoint
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/public_eligibility_refinement_20261022_v1"
SOURCE=Path("/restricted/physionet.org/files/inspire/1.4.2")
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def atomic(p,v):
 tmp=Path(str(p)+".tmp")
 with tmp.open("w") as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
 os.chmod(tmp,0o600);os.replace(tmp,p)
def main():
 start=time.time()
 if (OUT/"PUBLIC_ENDPOINT_COUNTS.json").exists():raise RuntimeError("Existing result: verify and reuse")
 lock=json.loads((OUT/"PUBLIC_ENDPOINT_RULE_LOCK.json").read_text())
 for name,h in lock["code_sha256"].items():assert sha(Path(__file__).with_name(name))==h
 x=pd.read_csv(OUT/"PRIVATE_FIRST_OPERATION_PROFILE.csv")
 assert sha(OUT/"PRIVATE_FIRST_OPERATION_PROFILE.csv")==lock["cohort_sha256"]
 assert x.subject_id.is_unique
 x["window_end"]=np.minimum(x.opend_time+10080,x.discharge_time)
 death=pd.to_numeric(x.inhosp_death_time,errors="coerce")
 x["window_end"]=np.where(death.ge(x.opend_time)&death.lt(x.window_end),death,x.window_end)
 by=x.set_index("subject_id")
 assert sha(SOURCE/"labs.csv.gz")==lock["labs_sha256"]
 kept=[]
 for q in pd.read_csv(SOURCE/"labs.csv.gz",chunksize=200000):
  q=q[q.subject_id.isin(by.index)&q.item_name.isin(["creatinine","bun","albumin","hb"])].copy()
  if not len(q):continue
  q["chart_time"]=pd.to_numeric(q.chart_time,errors="coerce");q["value"]=pd.to_numeric(q.value,errors="coerce")
  q=q.join(by[["opstart_time","window_end"]],on="subject_id",validate="many_to_one")
  q=q[np.isfinite(q.chart_time)&np.isfinite(q.value)&q.value.gt(0)&q.chart_time.ge(q.opstart_time-43200)&q.chart_time.le(q.window_end)&(q.item_name.eq("creatinine")|q.chart_time.lt(q.opstart_time))]
  if len(q):kept.append(q[["subject_id","chart_time","item_name","value"]])
 labs=pd.concat(kept,ignore_index=True) if kept else pd.DataFrame(columns=["subject_id","chart_time","item_name","value"])
 labs.to_csv(OUT/"PRIVATE_WINDOWED_LABS.csv.gz",index=False,compression="gzip")
 grouped={(p,i):g for (p,i),g in labs.groupby(["subject_id","item_name"],sort=False)}
 results=[]
 for r in x.itertuples(index=False):
  cr=grouped.get((r.subject_id,"creatinine"))
  pairs=[] if cr is None else cr[["chart_time","value"]].itertuples(index=False,name=None)
  z=derive_endpoint(pairs,r.opstart_time,r.opend_time,r.window_end)
  z.update(op_id=r.op_id,subject_id=r.subject_id,organ=r.organ,Age_released_bin=r.age,Sex_released_FM=r.sex)
  z["PreopCr_umolL"]=None if z["baseline_mgdl"] is None else z["baseline_mgdl"]*88.4
  for item,col,factor in [("bun","PreopBUN_mmolL",.357),("albumin","PreopAlb_gL",10),("hb","PreopHb_gL",10)]:
   g=grouped.get((r.subject_id,item));value=None
   if g is not None:
    p=g[(g.chart_time>=r.opstart_time-43200)&(g.chart_time<r.opstart_time)]
    if len(p):
     v=p.loc[p.chart_time.eq(p.chart_time.max()),"value"].unique()
     if len(v)==1:value=float(v[0])*factor
   z[col]=value
  results.append(z)
 frame=pd.DataFrame(results)
 support=pd.read_csv(OUT/"PRIVATE_RENAL_SUPPORT_COVERAGE.csv")
 frame=frame.merge(support,on=["op_id","subject_id"],how="left",validate="one_to_one")
 frame["endpoint_evaluable"]=frame.y_scr.notna()
 frame.to_csv(OUT/"PRIVATE_SCR_ENDPOINT_AND_MEASURED_INPUTS.csv",index=False)
 valid=frame[frame.endpoint_evaluable]
 sources={n:sha(OUT/n) for n in ["PUBLIC_ENDPOINT_RULE_LOCK.json","PRIVATE_SCR_ENDPOINT_AND_MEASURED_INPUTS.csv","PRIVATE_WINDOWED_LABS.csv.gz"]}
 report={"status":"PASS_locked_public_SCr_endpoint_construction","coded_first_operations":len(frame),"endpoint_evaluable":len(valid),"SCR_AKI_events":int(valid.y_scr.sum()),
  "SCR_event_rate":float(valid.y_scr.mean()),"stage_counts":{str(int(k)):int(v) for k,v in valid.stage_scr.value_counts().items()},
  "events_by_organ":valid.groupby("organ").agg(n=("y_scr","size"),events=("y_scr","sum")).astype(int).reset_index().to_dict("records"),
  "nonevaluable":len(frame)-len(valid),"missing_baseline":int(frame.baseline_mgdl.isna().sum()),"no_usable_post_sample_with_baseline":int((frame.baseline_mgdl.notna()&frame.usable_post_n.eq(0)).sum()),
  "evaluable_with_previously_recorded_RRT":int(valid.recorded_prior_RRT_positive.sum()),
  "evaluable_with_recorded_post_RRT_positive":int(valid.post_window_RRT_positive.sum()),
  "endpoint":"recorded postoperative SCr criteria; source perioperative baseline assumption, not expert-adjudicated Chinese clinical AKI",
  "first_observed_criterion_time_is_not_true_AKI_onset":True,"model_performance_computed":False,"Chinese_clinical_outcome_unchanged":True,
  "source_and_output_sha256":sources,"seconds":time.time()-start,"peak_RSS_MiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
 assert len(valid)>0 and set(valid.y_scr)<= {0,1}
 atomic(OUT/"PUBLIC_ENDPOINT_COUNTS.json",report);print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":main()

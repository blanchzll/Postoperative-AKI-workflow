"""Finite, single-owner development -> lock -> untouched holdout execution."""
from pathlib import Path
import os,json,time,fcntl,subprocess,hashlib,collections,sys,signal
import pandas as pd,numpy as np
from sklearn.metrics import average_precision_score,brier_score_loss,roc_auc_score
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).resolve().parent;OUT=ROOT/"outputs/pod1_update_20261017";PY=sys.executable
sys.path.insert(0,str(CODE));from gpu_memory import cuda_memory
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def writej(p,v):
 q=p.with_name(p.name+".tmp");q.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+chr(10));q.replace(p)
def state(phase,**extra):writej(OUT/"status.json",{"state":"running","phase":phase,"pid":os.getpid(),"epoch":time.time(),**extra})
def env(threads=1):
 e=os.environ.copy();e.update({k:str(threads) for k in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"]});return e
sys.path.insert(0,str(ROOT/"work/formal_development_20261018_v1"))
from core import resource_snapshot as actual_resources
def available():return actual_resources()["available_bytes"]
def jobs_run(jobs,phase):
 proto=json.loads((OUT/"protocol.json").read_text());waiting=list(jobs);running=[];finished=0
 logs=ROOT/"logs/pod1_update_20261017";logs.mkdir(mode=0o700,exist_ok=True)
 while waiting or running:
  for job,proc,fp in list(running):
   if proc.poll() is not None:
    fp.close();running.remove((job,proc,fp))
    if proc.returncode:raise RuntimeError("worker failed "+str(job)+" status "+str(proc.returncode))
    finished+=1
  while waiting and len(running)<min(proto["max_workers"],actual_resources()["effective_cpu"]):
   # Current available already accounts for live workers. Reserve a full new worker and OS headroom.
   if available()<proto["worker_memory_budget_bytes"]+proto["headroom_bytes"]:break
   can=None
   for i,j in enumerate(waiting):
    if j[-1]!="XGB" or sum(x[0][-1]=="XGB" for x in running)<proto["gpu_worker_limit"]:can=i;break
   if can is None:break
   job=waiting.pop(can)
   if job[-1]=="XGB" and cuda_memory()["free_bytes"]<2*1024**3+1024**3*(1+sum(x[0][-1]=="XGB" for x in running)):
    waiting.insert(can,job);break
   path=logs/("_".join(job)+".log")
   fp=path.open("a");proc=subprocess.Popen([PY,str(CODE/"worker.py"),*job,"--threads",str(proto["threads_per_worker"])],cwd=ROOT,stdout=fp,stderr=subprocess.STDOUT,env=env(1))
   running.append((job,proc,fp))
  state(phase,finished=finished,total=len(jobs),running=[{"job":j,"pid":p.pid} for j,p,f in running],waiting=len(waiting),mem_available_bytes=available())
  if waiting or running:time.sleep(5)
def manifests(line):return json.loads((OUT/line/"fold_manifest.json").read_text())["pairs"]
def lock_line(line):
 proto=json.loads((OUT/"protocol.json").read_text());params={};records=[]
 for branch,families in proto["families"].items():
  params[branch]={}
  for family in families:
   parts=[];choices=[]
   for i in range(5):
    d=OUT/line/"development"/branch/f"dev_fold_{i}"/family
    assert (d/"SUCCESS.json").exists()
    z=pd.read_csv(d/"predictions.csv",dtype={"group_hash":str});z["outer_fold"]=i;parts.append(z)
    if family!="Stacking":choices.append(json.loads((d/"tuning.json").read_text())["selected"])
   pooled=pd.concat(parts,ignore_index=True);assert pooled.excel_row.is_unique
   pooled.to_csv(OUT/line/(branch+"_"+family+"_development_oof.csv"),index=False)
   if choices:params[branch][family]=sorted(collections.Counter(choices).items(),key=lambda x:(-x[1],x[0]))[0][0]
   records.append({"line":line,"branch":branch,"family":family,"n":len(pooled),"events":int(pooled.y.sum()),"auroc":float(roc_auc_score(pooled.y,pooled.prob_calibrated)),"ap":float(average_precision_score(pooled.y,pooled.prob_calibrated)),"brier":float(brier_score_loss(pooled.y,pooled.prob_calibrated))})
 lock={"protocol_sha256":sha(OUT/"protocol.json"),"primary":"Prespecified LR all_pod1 minus all_preop; Brier primary","final_candidates":params,"no_heldout_winner_selection":True,"development_oof_metrics":records,"locked_epoch":time.time()}
 writej(OUT/line/"MODEL_LOCK.json",lock)
 return records
def main():
 lockfile=(ROOT/"work/.pod1_update.lock").open("a+")
 fcntl.flock(lockfile.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
 lockfile.seek(0);lockfile.truncate();lockfile.write(str(os.getpid())+chr(10));lockfile.flush()
 proto=json.loads((OUT/"protocol.json").read_text())
 watched=[CODE/n for n in ["prepare.py","worker.py","pipeline.py","protocol.json","gpu_memory.py"]]
 watched += [ROOT/"work/preop_temporal_python_20261017"/n for n in ["modeling.py","model_candidates.py","common.py"]]
 watched += [ROOT/"work/python_six_outcomes_20261017"/n for n in ["mixed_imputer.py","donor_helpers.py"]]
 watched += [ROOT/"work/v2_stable_imputation_20261017/stable_imputer.py"]
 writej(OUT/"code_freeze_manifest.json",{"files":{str(p.relative_to(ROOT)):sha(p) for p in watched},"epoch":time.time()})
 writej(OUT/"resource_admission.json",{"affinity":list(os.sched_getaffinity(0)),"mem_available_bytes":available(),"cgroup_memory_max":Path("/sys/fs/cgroup/memory.max").read_text().strip() if Path("/sys/fs/cgroup/memory.max").exists() else None,"cuda":cuda_memory(),"stage_pool_cleanup":"context-manager shutdown/join; every model fit in finite process"})
 state("preparing_observed_endpoint_and_new_fold_imputation")
 subprocess.run([PY,str(CODE/"prepare.py")],cwd=ROOT,check=True,env=env(1))
 jobs=[]
 for line in ["geography","temporal"]:
  for branch,families in proto["families"].items():
   for i in range(5):
    for family in families:
     if family!="Stacking":jobs.append((line,"development",branch,f"dev_fold_{i}",family))
 jobs_run(jobs,"nested_development_base_models")
 jobs_run([(line,"development",branch,f"dev_fold_{i}","Stacking") for line in ["geography","temporal"] for branch in ["all_preop","all_pod1"] for i in range(5)],"nested_development_stacking")
 records=[]
 for line in ["geography","temporal"]:records.extend(lock_line(line))
 pd.DataFrame(records).to_csv(OUT/"development_metrics.csv",index=False)
 state("frozen_development_before_holdout_transform")
 writej(OUT/"DEVELOPMENT_SELECTION_ACCEPTANCE.json",{"status":"PASS_fresh_corrected_POD1_development_selection_only","models_locked_before_fixed_refit":True,"heldout_predictions_not_computed_here":True,"next":"Qualified strict fixed-choice refitting and nested calibration using these newly selected candidates","epoch":time.time()})
 lockfile.close()
if __name__=="__main__":
 try:main()
 except Exception as error:
  writej(OUT/"status.json",{"state":"failed","error":repr(error),"pid":os.getpid(),"epoch":time.time()})
  raise

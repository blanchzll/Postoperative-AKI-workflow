"""Replacement dispatcher; frozen E fitting/search code and destination signatures."""
from pathlib import Path
import sys,os,json,time,fcntl,subprocess,traceback,importlib.util,argparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from resource_policy import *
p=argparse.ArgumentParser();p.add_argument("--engine-coordinator",required=True);args=p.parse_args()
engine=Path(args.engine_coordinator)
sys.path.insert(0,str(engine.parent))
import coordinator_e as frozen
from core import ROOT,OUT,CODE,PYTHON,atomic,sha,resource_snapshot,process_rss
AUDIT=ROOT/"outputs/ensemble_speedup_20261021_v2"
def main():
 lock=(OUT/"COORDINATOR_E.lock").open("w");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert engine==CODE/"coordinator_e.py"
 assert json.loads((OUT/"CODE_LOCK.json").read_text())=={x.name:sha(x) for x in CODE.glob("*.py")}
 own_lock={x.name:sha(x) for x in HERE.glob("*.py")}
 expected=json.loads((AUDIT/"SPEEDUP_CODE_LOCK.json").read_text())
 assert own_lock==expected
 assert json.loads((AUDIT/"QUALIFICATION.json").read_text())["status"]=="PASS_resource_only_dispatch_change"
 m=json.loads((OUT/"SCOPE_MANIFEST.json").read_text());jobs=frozen.build(m)
 done=set();running={};failed=[];start=time.time();last=0
 atomic(OUT/"status_e.json",{"state":"verifying_existing_checkpoints","pid":os.getpid(),"updated":start,"running":[],"failed":[],"final_model_locked":False})
 for j in jobs:
  if frozen.good(j):done.add(j["id"])
 atomic(AUDIT/"REUSED_AT_HANDOFF.json",{"time":time.time(),"verified_completed_tasks":len(done),"no_completed_tasks_refitted":True,"completed_ids_sha256":frozen.digest(sorted(done))})
 peaks=historical_envelopes(json.loads((AUDIT/"RESOURCE_HISTORY.json").read_text()))
 jobs.sort(key=lambda j:j["priority"]);cpu=CPUShare()
 time.sleep(2)
 try:
  while len(done)<len(jobs):
   for jid,v in list(running.items()):
    pp=v["process"]
    if pp.poll() is None:continue
    v["log"].close();j=v["job"]
    if pp.returncode==0 and frozen.good(j):
     done.add(jid);r=json.loads(Path(j["dest"]).read_text())
     peak=max(r.get("peak_model_rss_bytes",r.get("peak_rss_bytes",0)),v.get("observed_rss",0))
     peaks[key(j)]=max(peaks.get(key(j),0),peak)
    else:failed.append({"id":jid,"exit":pp.returncode,"log":str(v["logpath"])})
    del running[jid]
   snap=resource_snapshot();effective=snap["effective_cpu"]
   share=cpu.sample(effective,[v["process"].pid for v in running.values()])
   rss={jid:process_rss(v["process"].pid) for jid,v in running.items()}
   for jid,v in running.items():
    v["observed_rss"]=max(v.get("observed_rss",0),rss[jid])
    # React to observed growth before a completed-task peak becomes available.
    v["reservation"]=max(v["reservation"],int(rss[jid]*1.25))
   growth=sum(max(0,v["reservation"]-rss[jid]) for jid,v in running.items())
   budget=snap["available_bytes"]-max(4*G,snap["available_bytes"]*.25)-growth
   available_cpu=max(0,share-len(running))
   stat=os.statvfs(OUT);free=stat.f_bavail*stat.f_frsize
   # Higher throughput by independent single-thread tasks; same existing seeds and search.
   if not failed and free>60*G:
    for j in jobs:
     jid=j["id"]
     if jid in done or jid in running or not set(j["depends"])<=done:continue
     need=reservation(j,peaks)
     if budget<need or available_cpu<1:continue
     v=frozen.launch(j,1);v["reservation"]=need;running[jid]=v
     budget-=need;available_cpu-=1
   if time.time()-last>=15 or failed:
    assert expected=={x.name:sha(x) for x in HERE.glob("*.py")},"Speedup source changed"
    assert json.loads((OUT/"CODE_LOCK.json").read_text())=={x.name:sha(x) for x in CODE.glob("*.py")},"Frozen scientific code changed"
    counts={k:{"complete":sum(j["id"] in done and j["kind"]==k for j in jobs),"total":sum(j["kind"]==k for j in jobs)} for k in ["coarse","search","fit","ensemble"]}
    state="failed_draining_owned_workers" if failed else ("running" if running else ("waiting_disk" if free<=60*G else "waiting_memory"))
    now=time.time()
    atomic(OUT/"status_e.json",{"state":state,"pid":os.getpid(),"updated":now,"started":start,"completed_tasks":len(done),"total_tasks":len(jobs),"counts":counts,
      "running":[{"id":jid,"pid":v["process"].pid,"threads":1,"reserved_MiB":round(v["reservation"]/M,1)} for jid,v in running.items()],"failed":failed,
      "resources":snap,"data_free_bytes":free,"dispatch_policy":"measured_memory_and_actual_CPU_headroom_single_thread_tasks","measured_other_CPU_cores":cpu.other_cores,"own_CPU_budget":share,
      "final_model_locked":False,"entire_research_complete":False})
    cur=ROOT/"outputs/CURRENT_ANALYSIS.json";rec=json.loads(cur.read_text())
    rec["strict_ensemble_calibration"]={"state":state,"pid":os.getpid(),"status_file":str(OUT/"status_e.json"),"updated":now,"counts":counts,"dispatch_source":str(HERE/"coordinator_fast.py"),"model_lock_complete":False};atomic(cur,rec)
    atomic(AUDIT/"live_resources.json",{"time":now,"owned_RSS_bytes":sum(rss.values()),"RAM_headroom_bytes":max(4*G,snap["available_bytes"]*.25),"growth_reserved_bytes":growth,
     "measured_other_CPU_cores":cpu.other_cores,"own_CPU_budget":share,"live_workers":len(running),"no_unrelated_process_control":True})
    last=now
   if failed and not running:raise RuntimeError("Task failed; drain complete, checkpoints retained, no unchanged retry")
   time.sleep(5)
  atomic(OUT/"COMPUTE_BATCH_ACCEPTANCE.json",{"status":"PASS","tasks":len(jobs),"new_scopes":648,"first_layer_route_tasks":180,"source_hashes_unchanged":True,"task_owned_workers_remaining":0,"dispatch_change_audit":str(AUDIT)})
  env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
  subprocess.run([str(PYTHON),"-B",str(CODE/"complete_e.py")],cwd=ROOT,env=env,check=True)
  atomic(OUT/"status_e.json",{"state":"complete_strict_calibration_internal_evaluation","updated":time.time(),"complete":len(jobs),"total":len(jobs),"task_owned_workers_remaining":0,"final_model_locked":False,"entire_research_complete":False})
 finally:
  for v in running.values():v["process"].wait();v["log"].close()
  lock.close()
if __name__=="__main__":
 try:main()
 except Exception:
  error={"time":time.time(),"traceback":traceback.format_exc()}
  atomic(AUDIT/"FAST_COORDINATOR_FAILURE.json",error);atomic(OUT/"COORDINATOR_E_FAILURE.json",error);raise

"""Drain owned workers, preserve checkpoints, switch only lightweight dispatcher."""
from pathlib import Path
import sys,os,json,time,signal,subprocess,shutil,traceback
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
CODE=ROOT/"work/ensemble_calibration_20261020_v1"
sys.path.insert(0,str(CODE))
from core import atomic,sha,PYTHON,OUT
import coordinator_e as engine
AUDIT=ROOT/"outputs/ensemble_speedup_20261021_v2"
def proc(pid):
 try:
  p=Path("/proc")/str(pid);a=(p/"stat").read_text().split(") ",1)[1].split()
  return {"pid":pid,"state":a[0],"start_ticks":a[19],"cmd":(p/"cmdline").read_bytes().replace(b"\0",b" ").decode(),"argv":(p/"cmdline").read_bytes().split(b"\0")[:-1]}
 except OSError:return None
def main():
 assert json.loads((AUDIT/"QUALIFICATION.json").read_text())["status"]=="PASS_resource_only_dispatch_change"
 lock=(AUDIT/"HANDOFF.lock").open("w")
 import fcntl;fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 original=json.loads((OUT/"status_e.json").read_text());pid=original["pid"];before=proc(pid)
 assert before and str(CODE/"coordinator_e.py") in before["cmd"] and before["state"]!="T"
 old_stamp=before["start_ticks"];newpid=None;stopped=False;old_ended=False
 atomic(AUDIT/"BEFORE_HANDOFF_STATUS.json",original)
 for f in ["LAUNCH_E.json","CODE_LOCK.json","FUNCTIONAL_QUALIFICATION.json"]:
  shutil.copyfile(OUT/f,AUDIT/("ORIGINAL_"+f))
 expected=json.loads((OUT/"CODE_LOCK.json").read_text())
 assert expected=={p.name:sha(p) for p in CODE.glob("*.py")}
 jobs=engine.build(json.loads((OUT/"SCOPE_MANIFEST.json").read_text()));bank={j["id"]:j for j in jobs}
 try:
  os.kill(pid,signal.SIGSTOP);stopped=True
  while proc(pid)["state"]!="T":time.sleep(.02)
  children_file=Path("/proc")/str(pid)/"task"/str(pid)/"children"
  children=[];already_exited=[]
  for x in children_file.read_text().split():
   v=proc(int(x))
   if not v:continue
   if v["state"]=="Z" and not v["cmd"]:
    # Zombie has no command line and consumes no model resources.
    stat=(Path("/proc")/str(v["pid"])/"stat").read_text().split(") ",1)[1].split()
    assert int(stat[-1])==0,"Previously exited child failed"
    prior=next((r for r in original.get("running",[]) if r["pid"]==v["pid"]),None)
    if prior is not None:
     assert engine.good(bank[prior["id"]]),"Unaccepted exited child"
     already_exited.append({"pid":v["pid"],"job_id":prior["id"],"accepted":True})
    else:
     # It finished after the last status snapshot; new dispatcher verifies all
     # result receipts before admitting any task, including this finished task.
     already_exited.append({"pid":v["pid"],"exit_status":0,"not_in_last_status":True,"full_checkpoint_verification_before_dispatch":True})
    continue
   assert str(CODE) in v["cmd"],v["cmd"]
   args=[a.decode() for a in v.pop("argv")]
   requests=[Path(a) for a in args if a.startswith(str(OUT/"requests")) and a.endswith(".json")]
   if requests:jid=requests[0].stem
   else:
    sp=next(Path(a) for a in args if a.endswith("/SCOPE.json"))
    jid="coarse_"+json.loads(sp.read_text())["id"]
   assert jid in bank;children.append({**v,"job_id":jid})
  atomic(AUDIT/"HANDOFF_STATE.json",{"state":"draining_existing_owned_workers","coordinator_pid":pid,"coordinator_start_ticks":old_stamp,"owned_children":children,"already_exited_children":already_exited,"started":time.time(),"resume_guard":True,"active_fits_not_interrupted":True})
  deadline=time.time()+1800
  while True:
   live=[]
   for x in children:
    p=proc(x["pid"])
    if p and p["start_ticks"]==x["start_ticks"] and p["state"]!="Z":live.append(x)
   if not live:break
   if time.time()>deadline:
    os.kill(pid,signal.SIGCONT);stopped=False
    atomic(AUDIT/"HANDOFF_STATE.json",{"state":"deferred_existing_workers_resumed","time":time.time(),"live_workers":len(live),"no_work_lost":True});return
   atomic(AUDIT/"HANDOFF_STATE.json",{"state":"draining_existing_owned_workers","coordinator_pid":pid,"coordinator_start_ticks":old_stamp,"live_children":len(live),"deadline":deadline,"updated":time.time(),"active_fits_not_interrupted":True})
   time.sleep(10)
  for x in children:assert engine.good(bank[x["job_id"]]),"Unaccepted child: "+x["job_id"]
  assert expected=={p.name:sha(p) for p in CODE.glob("*.py")}
  # Terminate only drained dispatcher; no model worker or unrelated PID receives signals.
  atomic(AUDIT/"DRAIN_ACCEPTANCE.json",{"status":"PASS","completed_children_verified":[x["job_id"] for x in children],"already_exited_children":already_exited,"no_active_owned_fit_remaining":True,"scientific_code_unchanged":True,"time":time.time()})
  os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT);stopped=False
  for _ in range(100):
   p=proc(pid)
   if not p or p["state"]=="Z":break
   time.sleep(.1)
  else:raise RuntimeError("Drained dispatcher did not exit")
  old_ended=True
  lp=AUDIT/"FAST_COORDINATOR.log";h=lp.open("a");env=os.environ.copy()
  env.update({k:"1" for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"]})
  env["PYTHONDONTWRITEBYTECODE"]="1"
  cmd=[str(PYTHON),"-B",str(HERE/"coordinator_fast.py"),"--engine-coordinator",str(CODE/"coordinator_e.py")]
  new=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=h,stderr=subprocess.STDOUT,start_new_session=True);h.close();newpid=new.pid
  time.sleep(3);assert new.poll() is None,"New coordinator exited; see log"
  identity=proc(newpid)
  launch={"pid":newpid,"start_ticks":identity["start_ticks"],"time":time.time(),"command":cmd,"previous_dispatcher":pid,"previous_workers_drained":True,"no_scientific_worker_source_modified":True,"no_completed_model_refitted":True,"code_lock_sha256":sha(AUDIT/"SPEEDUP_CODE_LOCK.json")}
  atomic(AUDIT/"LAUNCH_FAST.json",launch);atomic(OUT/"LAUNCH_E_CURRENT.json",launch)
  atomic(AUDIT/"HANDOFF_STATE.json",{"state":"switched_to_measured_resource_dispatcher","time":time.time(),"new_pid":newpid,"old_pid":pid,"completed_children_preserved":len(children),"new_coordinator_initializing":True})
  print(json.dumps(launch),flush=True)
 except Exception:
  error={"state":"handoff_failed","time":time.time(),"traceback":traceback.format_exc(),"old_ended":old_ended,"new_pid":newpid}
  if stopped and not old_ended:
   p=proc(pid)
   if p and p["start_ticks"]==old_stamp:os.kill(pid,signal.SIGCONT);error["original_dispatcher_resumed"]=True
  if old_ended and (newpid is None or not proc(newpid)):
   h=(AUDIT/"ROLLBACK_COORDINATOR.log").open("a")
   pp=subprocess.Popen([str(PYTHON),"-B",str(CODE/"coordinator_e.py")],cwd=ROOT,stdout=h,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True);h.close()
   error["rollback_original_pid"]=pp.pid
  atomic(AUDIT/"HANDOFF_FAILURE.json",error);atomic(AUDIT/"HANDOFF_STATE.json",error);raise
 finally:lock.close()
if __name__=="__main__":main()

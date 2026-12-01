"""Resource-admitted finite development imputation stage, preserving shared jobs."""
from pathlib import Path
import os,sys,json,time,hashlib,subprocess,fcntl,math,signal
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).resolve().parent
OUT=ROOT/"outputs/v2_imputation_development_20261017";LOG=ROOT/"logs/v2_imputation_development_20261017"
G=1024**3
def atomic(p,v):
    q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n");os.replace(q,p)
def available():return next(int(s.split()[1])*1024 for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:"))
def rss(pid):
    try:return next(int(s.split()[1])*1024 for s in (Path("/proc")/str(pid)/"status").read_text().splitlines() if s.startswith("VmRSS:"))
    except (FileNotFoundError,StopIteration):return 0
def stage(state,**kw):atomic(OUT/"status.json",{"state":state,"pid":os.getpid(),"epoch":time.time(),**kw})
def jobpath(j):return OUT/j[0]/("inner_"+str(j[1]))/j[2]/"COMPLETE.json"
def main():
    OUT.mkdir(mode=0o700,exist_ok=True);LOG.mkdir(mode=0o700,parents=True,exist_ok=True)
    q=json.loads((ROOT/"outputs/v2_stable_imputation_20261017/FUNCTIONAL_QUALIFICATION.json").read_text())
    assert len(q["six_methods"])==6 and q["state"].startswith("functional_qualification_passed")
    assert hashlib.sha256((ROOT/"work/v2_stable_imputation_20261017/stable_imputer.py").read_bytes()).hexdigest()==q["new_source_sha256"]
    assert (ROOT/"outputs/v2_development_inputs_20261017/INPUT_ACCEPTANCE.json").exists()
    assert str(OUT.resolve()).startswith("/data/") and os.path.ismount("/data")
    stat=os.statvfs(OUT);assert stat.f_bavail*stat.f_frsize>12*G
    try:os.nice(5)
    except OSError:pass
    # Existing model owner finishes normally; only one controller owns this lock.
    with (ROOT/"work/.pod1_update.lock").open("a+") as lock:
        while True:
            try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                stage("queued_for_existing_owner");time.sleep(10)
        lock.seek(0);lock.truncate();lock.write(str(os.getpid())+"\n");lock.flush()
        methods=["random_forest","mean_mode","knn","cart","bayes","pmm"]
        jobs=[(line,i,m) for m in methods for line in ["geography","temporal"] for i in range(3)]
        waiting=[];completed=[];running=[];errors=[]
        for j in jobs:
            if jobpath(j).exists():
                v=json.loads(jobpath(j).read_text())
                for file,h in v["outputs_sha256"].items():assert hashlib.sha256((jobpath(j).parent/file).read_bytes()).hexdigest()==h
                completed.append(j)
            else:waiting.append(j)
        affinity=len(os.sched_getaffinity(0));headroom=3*G
        rfslots_at_start=max(1,min(6,max(1,(available()-headroom)//(2*G))))
        admission={"effective_cpu_affinity":affinity,"MemAvailable_at_start":available(),"headroom_bytes":headroom,"reserve_RF_bytes":2*G,"reserve_other_bytes":768*1024**2,"filesystem":str(OUT.resolve()),"physical_free_bytes":stat.f_bavail*stat.f_frsize,"initial_loadavg":Path("/proc/loadavg").read_text().strip(),"task_nice":os.nice(0),"GPU_note":"No qualified statistically equivalentGPU implementation for these exact six imputers; CPU used. Later supportedXGB models remainGPU candidates."}
        atomic(OUT/"RESOURCE_ADMISSION.json",admission)
        while waiting or running:
            for rec in list(running):
                p=rec["proc"]
                if p.poll() is not None:
                    rec["log"].close();running.remove(rec)
                    if p.returncode!=0 or not jobpath(rec["job"]).exists():
                        errors.append({"job":rec["job"],"returncode":p.returncode});waiting.clear()
                    else:completed.append(rec["job"])
            while waiting and not errors:
                freecpu=affinity-sum(v["threads"] for v in running)
                if freecpu<1:break
                pending=sum(max(0,v["reserve"]-rss(v["proc"].pid)) for v in running)
                mem=available()-pending
                selected=None
                for j in waiting:
                    reserve=2*G if j[2]=="random_forest" else 768*1024**2
                    if mem>headroom+reserve:selected=(j,reserve);break
                if selected is None:break
                j,reserve=selected
                if j[2]=="random_forest":
                    slots=max(1,min(sum(w[2]=="random_forest" for w in waiting),max(1,rfslots_at_start-sum(v["job"][2]=="random_forest" for v in running))))
                    threads=max(1,freecpu//slots)
                else:threads=1
                fp=(LOG/("_".join(map(str,j))+".log")).open("a")
                env=os.environ.copy()
                for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"]:env[key]="1"
                p=subprocess.Popen([sys.executable,str(CODE/"impute_worker.py"),j[0],str(j[1]),j[2],str(threads)],cwd=ROOT,stdout=fp,stderr=subprocess.STDOUT,env=env)
                running.append({"job":j,"proc":p,"log":fp,"reserve":reserve,"threads":threads});waiting.remove(j)
            mem=available()
            if mem<768*1024**2 and running:
                largest=max(running,key=lambda v:rss(v["proc"].pid))
                largest["proc"].terminate()
                errors.append({"job":largest["job"],"reason":"Critical memory headroom reached; terminate only our unfinished worker, preserve completed caches"});waiting.clear()
            stage("running" if not errors else "draining_own_workers_after_failure",phase="development_inner_imputation",completed=len(completed),total=len(jobs),waiting=len(waiting),running=[{"job":v["job"],"pid":v["proc"].pid,"threads":v["threads"],"rss_bytes":rss(v["proc"].pid)} for v in running],MemAvailable=mem,errors=errors,best_method_selected=False,final_evaluation_fitted=False)
            if waiting or running:time.sleep(5)
        if errors:
            stage("failed_checkpointed",errors=errors,completed=len(completed),total=len(jobs),owned_workers_exited=True)
            raise RuntimeError("Stage failure: inspect scoped logs; no identical automatic retry")
        receipts=[json.loads(jobpath(j).read_text()) for j in jobs]
        atomic(OUT/"STAGE_ACCEPTANCE.json",{"state":"development_imputation_inputs_complete_comparison_pending","completed":len(receipts),"total":len(jobs),"all_real_case_stability_checks_passed":all(z["case_stable_real_data_checks_passed"] for z in receipts),"only_development_training_fits":True,"best_method_selected":False,"final_evaluation_fitted":False,"owned_workers_exited_and_logs_closed":True})
        stage("complete",phase="development_imputation_inputs_complete_nine_model_comparison_pending",completed=len(receipts),total=len(jobs),best_method_selected=False,final_evaluation_fitted=False)
if __name__=="__main__":main()

"""Matched branches reuse reviewed fitting/calibration implementations; all tuning is training-only."""
from pathlib import Path
import sys,json,time,hashlib,gc,argparse
import numpy as np,pandas as pd,joblib
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/"outputs/pod1_update_20261017";OUT=BASE
sys.path.insert(0,str(ROOT/"work/preop_temporal_python_20261017"))
import modeling as M
from model_candidates import model_candidates
FAMILIES=["LR","RF","XGB"]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def writej(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+chr(10))
def pairs():return json.loads((OUT/"fold_manifest.json").read_text())["pairs"]
def pair(name,branch):return next(p for p in pairs() if p["name"]==name and p["branch"]==branch)
def dest(mode,branch,name,family):return OUT/mode/branch/name/family
def signature(mode,branch,name,family):return {"protocol_sha256":sha(BASE/"protocol.json"),"worker_sha256":sha(Path(__file__)),"cache_sha256":sha(OUT/"imputed"/branch/name/"data.joblib"),"mode":mode,"branch":branch,"pair":name,"family":family}
def done(mode,branch,name,family):
 d=dest(mode,branch,name,family)
 if not (d/"SUCCESS.json").exists():return False
 assert json.loads((d/"SUCCESS.json").read_text())==signature(mode,branch,name,family)
 return all((d/x).exists() for x in ["predictions.csv","model.joblib","selected_inner_oof.csv","tuning.json"])
def load(branch,name):return joblib.load(OUT/"imputed"/branch/name/"data.joblib")
def save(d,meta,raw,cal,t,branch,family):M.save_prediction(d,meta,raw,cal,t,branch,family)
def base(mode,branch,name,family,threads):
 if done(mode,branch,name,family):return
 p=pair(name,branch);d=dest(mode,branch,name,family);d.mkdir(parents=True,exist_ok=True);data=load(branch,name);sp=data["spec"]
 if mode=="development":
  parts=[q for q in pairs() if q["role"]=="development_inner" and q["outer"]==p["outer"] and q["branch"]==branch];assert len(parts)==3
  inner=[(q,load(branch,q["name"])) for q in parts];best_ap=-np.inf;scores=[];best=None
  for candidate,est in model_candidates(42,threads,True)[family]:
   parts=[]
   for q,v in inner:
    pipe,prob,ww=M.fit_predict(est,sp,v["train"],v["train_meta"],v["valid"])
    z=v["valid_meta"][["excel_row","group_hash","y"]].copy();z["prob"]=prob;z["inner"]=q["inner"];parts.append(z);del pipe
   ip=pd.concat(parts,ignore_index=True);assert ip.excel_row.is_unique and set(ip.excel_row)==set(data["train_meta"].excel_row)
   ap=float(average_precision_score(ip.y,ip.prob));scores.append({"candidate":candidate,"inner_AP":ap})
   if ap>best_ap:best_ap=ap;best=(candidate,est,ip.copy())
  candidate,est,ip=best
 else:
  lock=json.loads((OUT/"MODEL_LOCK.json").read_text());assert lock["protocol_sha256"]==sha(BASE/"protocol.json")
  candidate=lock["final_candidates"][branch][family];est=dict(model_candidates(42,threads,True)[family])[candidate];parts=[]
  for i in range(5):
   z=pd.read_csv(dest("development",branch,f"dev_fold_{i}",family)/"predictions.csv",dtype={"group_hash":str})
   z=z[["excel_row","group_hash","y","prob_raw"]].rename(columns={"prob_raw":"prob"});z["inner"]=i;parts.append(z)
  ip=pd.concat(parts,ignore_index=True);assert ip.excel_row.is_unique and set(ip.excel_row)==set(data["train_meta"].excel_row);scores=[]
 cal,t=M.calibrate(ip);pipe,prob,ww=M.fit_predict(est,sp,data["train"],data["train_meta"],data["valid"])
 save(d,data["valid_meta"],prob,cal,t,branch,family);ip.to_csv(d/"selected_inner_oof.csv",index=False)
 joblib.dump({"pipeline":pipe,"calibrator":cal,"threshold80":t,"feature_columns":list(data["train"]),"imputer_path":str(OUT/"imputed"/branch/name/"state.joblib")},d/"model.joblib",compress=3)
 writej(d/"tuning.json",{"selected":candidate,"candidate_scores":scores,"threads":threads,"warnings":ww,"calibrator_slope":float(cal.coef_[0,0]),"threshold80":t})
 writej(d/"SUCCESS.json",signature(mode,branch,name,family));print("BASE_DONE",mode,branch,name,family,flush=True)
def align(frames,probcol):
 first=frames[FAMILIES[0]].sort_values("excel_row").reset_index(drop=True)
 out=first[["excel_row","group_hash","y"]].copy()
 for f,z in frames.items():
  z=z.sort_values("excel_row").reset_index(drop=True)
  assert first[["excel_row","group_hash","y"]].equals(z[["excel_row","group_hash","y"]])
  out[f]=z[probcol].to_numpy()
 return out
def stack(mode,branch,name):
 if done(mode,branch,name,"Stacking"):return
 for f in FAMILIES:assert done(mode,branch,name,f)
 d=dest(mode,branch,name,"Stacking");d.mkdir(parents=True,exist_ok=True)
 frames={f:pd.read_csv(dest(mode,branch,name,f)/"selected_inner_oof.csv",dtype={"group_hash":str}) for f in FAMILIES}
 oof=align(frames,"prob");folds=frames["LR"].set_index("excel_row").loc[oof.excel_row,"inner"].to_numpy()
 for f in FAMILIES:assert np.array_equal(folds,frames[f].set_index("excel_row").loc[oof.excel_row,"inner"].to_numpy())
 meta,cal,t,ip=M.stack_fit(oof,folds)
 frames={f:pd.read_csv(dest(mode,branch,name,f)/"predictions.csv",dtype={"group_hash":str}) for f in FAMILIES}
 va=align(frames,"prob_raw");vm=frames["LR"].set_index("excel_row").loc[va.excel_row].reset_index()[["excel_row","group_hash","center","y","surgery_date"]]
 with threadpool_limits(limits=1):prob=meta.predict_proba(va[FAMILIES])[:,1]
 save(d,vm,prob,cal,t,branch,"Stacking");ip.to_csv(d/"selected_inner_oof.csv",index=False);oof.to_csv(d/"meta_training_base_oof.csv",index=False)
 joblib.dump({"meta_model":meta,"calibrator":cal,"threshold80":t,"base_families":FAMILIES},d/"model.joblib",compress=3)
 writej(d/"tuning.json",{"meta_C":1,"fixed_bases":FAMILIES,"threshold80":t});writej(d/"SUCCESS.json",signature(mode,branch,name,"Stacking"));print("STACK_DONE",mode,branch,name,flush=True)
if __name__=="__main__":
 a=argparse.ArgumentParser();a.add_argument("line",choices=["geography","temporal"]);a.add_argument("mode",choices=["development","geography","temporal"]);a.add_argument("branch",choices=["all_preop","all_pod1","matched_preop","matched_endop","matched_pod1"]);a.add_argument("name");a.add_argument("family",choices=FAMILIES+["Stacking"]);a.add_argument("--threads",type=int,required=True);z=a.parse_args()
 OUT=BASE/z.line
 frozen=json.loads((BASE/"code_freeze_manifest.json").read_text())
 for rel,digest in frozen["files"].items():assert sha(ROOT/rel)==digest,rel
 if z.family=="Stacking":stack(z.mode,z.branch,z.name)
 else:base(z.mode,z.branch,z.name,z.family,z.threads)
 gc.collect()

"""Verify frozen artifacts or reproduce saved predictions without model training."""
from pathlib import Path
import sys,json,hashlib,argparse
import pandas as pd,numpy as np,joblib
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"outputs/pod1_update_20261017"
sys.path.insert(0,str(ROOT/"work/python_six_outcomes_20261017"))
from mixed_imputer import MixedImputer
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 parser=argparse.ArgumentParser();parser.add_argument("--verify-only",action="store_true");parser.add_argument("--all",action="store_true");args=parser.parse_args()
 if not(args.verify_only or args.all):parser.error("choose --verify-only or --all")
 proto=json.loads((OUT/"protocol.json").read_text())
 assert sha(ROOT/proto["source"])==proto["source_sha256"]
 for manifest in ["locked_prediction_manifest.json","code_freeze_manifest.json","deployment_inputs_manifest.json"]:
  data=json.loads((OUT/manifest).read_text())
  for rel,digest in data.get("files",data).items():assert sha(ROOT/rel)==digest,rel
 assert json.loads((OUT/"final_acceptance.json").read_text())["status"]=="passed"
 if args.verify_only:print("VERIFIED_FROZEN_INPUTS_CODE_AND_PREDICTIONS");return
 count=0
 for line in ["geography","temporal"]:
  for branch,families in proto["families"].items():
   cache=OUT/line/"imputed"/branch/line
   raw=joblib.load(OUT/line/"pairs"/branch/(line+".joblib"))
   imputer=joblib.load(cache/"state.joblib")
   x=imputer.transform(raw["valid"][imputer.cols])
   x.index=raw["valid_meta"].excel_row
   for family in families:
    d=OUT/line/line/branch/line/family
    target=pd.read_csv(d/"predictions.csv")
    model=joblib.load(d/"model.joblib")
    if family=="Stacking":
     z=pd.DataFrame({f:pd.read_csv(OUT/line/line/branch/line/f/"predictions.csv").set_index("excel_row").loc[target.excel_row,"prob_raw"].to_numpy() for f in ["LR","RF","XGB"]})
     with threadpool_limits(limits=1):prob=model["meta_model"].predict_proba(z)[:,1]
    else:
     with threadpool_limits(limits=1):prob=model["pipeline"].predict_proba(x.loc[target.excel_row])[:,1]
    if family=="XGB":np.testing.assert_array_equal(prob.astype(np.float32),target.prob_raw.to_numpy().astype(np.float32))
    else:np.testing.assert_allclose(prob,target.prob_raw,rtol=0,atol=1e-12)
    p=np.clip(np.asarray(prob),1e-6,1-1e-6)
    cal=model["calibrator"].predict_proba(np.log(p/(1-p)).reshape(-1,1))[:,1]
    np.testing.assert_allclose(cal,target.prob_calibrated,rtol=0,atol=1e-10)
    count+=1
 print("REPRODUCED",count,"LOCKED_PIPELINES_WITHOUT_TRAINING")
if __name__=="__main__":main()

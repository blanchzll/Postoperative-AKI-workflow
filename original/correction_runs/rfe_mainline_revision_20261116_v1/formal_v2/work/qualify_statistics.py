
"""Numerical regression checks for the weighted and original expanded estimands."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e
import statistics_core as s

def main():
    max_error = 0.
    functions = 0
    native_checks = []
    for context,family in [("geography_preop","LR"),("temporal_preop","Voting")]:
        path=e.SOURCE/f"outputs/formal_evaluation_20261023_v1/{context}/private_predictions/preop_full_champion_{family}/PREDICTIONS.csv"
        frame=pd.read_csv(path,dtype={"group_hash":str},float_precision="round_trip")
        frame,weights,proof=s.aligned_weights(context,frame)
        risk=s.FixedRisk(frame.y,frame.prob_calibrated,frame.group_hash,frame.excel_row.astype(str))
        for draw in list(range(25))+[999,1999]:
            weight=weights[draw]
            actual=s.score(risk,weight)
            index,groups,records=s.native.expanded(weight,frame.group_hash,frame.excel_row.astype(str))
            expected=s.native.summary(frame.y.to_numpy()[index],frame.prob_calibrated.to_numpy()[index],groups,records)
            errors=[abs(actual[key]-expected[key]) for key in actual if key in expected and actual[key] is not None and expected[key] is not None]
            error=max(errors)
            assert error<1e-9,(context,draw,error)
            max_error=max(max_error,error)
            prefix=s.capture_prefix(risk,weight)
            expanded=np.repeat(risk.order,weight[risk.order])
            truth=np.r_[0,np.cumsum(risk.y[expanded])]
            np.testing.assert_array_equal(s.captured_at(prefix,np.arange(len(truth))),truth)
            targets=np.arange(int(truth[-1])+1)
            np.testing.assert_array_equal(s.minimum_reviews(prefix,targets),np.searchsorted(truth,targets,side="left"))
            functions+=len(errors)+2
        native_checks.append(proof)
    benchmark=e.SOURCE/"outputs/published_benchmark_comparison_20261024_v1"
    receipts=json.loads((benchmark/"BOOTSTRAP_RECEIPTS.json").read_text())
    chen=[]
    for line in ["geography","temporal"]:
        frame=pd.read_csv(benchmark/f"private_Chen_{line}_scores.csv",dtype={"group_hash":str},float_precision="round_trip")
        raw,weights,proof=s.eligible_weights(frame,receipts["Chen_"+line]["resample_weight_sha256"])
        chen.append({"line":line,"n":len(raw),"events":int(raw.y.sum()),**proof})
    output=e.OUT/"statistics_preflight";output.mkdir(exist_ok=True)
    e.atomic(output/"QUALIFICATION.json",{
        "status":"PASS_WEIGHTED_FUNCTIONS_AND_ORIGINAL_BOOTSTRAP_STREAMS",
        "checks":functions,"max_abs_error":max_error,
        "native_main_weight_sources":native_checks,"Chen_exact_streams":chen,
        "code_sha256":e.sha(s.__file__),"new_model_fits":0,"new_model_target_scores":0
    })
    print(json.dumps({"status":"PASS","checks":functions,"max_abs_error":max_error,"Chen":chen}),flush=True)
if __name__=="__main__":
    main()


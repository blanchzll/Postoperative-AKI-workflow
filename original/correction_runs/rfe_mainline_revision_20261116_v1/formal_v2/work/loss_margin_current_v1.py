"""Original loss-margin grid evaluated for the new fixed primary models."""
from pathlib import Path
import sys
import json
import time
import hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import engine as e
import numpy as np
import pandas as pd

OUT=e.OUT/"loss_margin_current_v1"
EVAL=e.OUT/"evaluation_augmented_v2"

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    annex=json.loads((e.ROOT/"DEPENDENT_ANALYSES_ANNEX_V1.json").read_text())
    grid=[float(value) for value in annex["loss_margin_grid"]]
    assert grid==[value/2 for value in range(21)]
    contexts=json.loads((EVAL/"CONTEXTS.json").read_text())
    points=pd.read_csv(EVAL/"POINT_ESTIMATES.csv",float_precision="round_trip")
    bounds=[]
    decisions=[]
    checks=[]
    for line in ["geography","temporal"]:
        context=next(row for row in contexts if row["context"]==line+"_preop")
        assert e.sha(context["data"])==context["data_sha256"]
        frame=pd.read_csv(context["data"],dtype={"group_hash":str},float_precision="round_trip")
        n=len(frame);y=frame.y.to_numpy(dtype=int)
        for mode,suffix in [("calibrated",""),("raw","__raw")]:
            base_name="new_RF_RFE_oneSE"+suffix
            full_name="reference_full27"+suffix
            source=[]
            for name in [base_name,full_name]:
                path=EVAL/"metric_samples"/context["context"]/(name+".npz")
                payload=np.load(path,allow_pickle=False)
                source.append((payload["fields"].tolist(),payload["samples"],e.sha(path)))
            assert source[0][0]==source[1][0]
            assert source[0][1].shape[0]==source[1][1].shape[0]==2000
            point_base=points[(points.context==context["context"])&(points.model==base_name)].iloc[0]
            point_full=points[(points.context==context["context"])&(points.model==full_name)].iloc[0]
            for budget in [10,20]:
                field=f"capacity{budget}_captured_per1000"
                column=source[0][0].index(field)
                loss=source[1][1][:,column]-source[0][1][:,column]
                assert np.isfinite(loss).all()
                lower,upper=np.quantile(loss,[.025,.975],method="linear")
                estimate=float(point_full[field]-point_base[field])
                count=(budget*n+99)//100
                captured=[]
                for name in [base_name,full_name]:
                    order=sorted(range(n),key=lambda index:(-float(frame.iloc[index][name]),
                                                           str(frame.iloc[index].group_hash),
                                                           str(frame.iloc[index].excel_row)))
                    captured.append(int(y[order[:count]].sum()))
                scalar=(captured[1]-captured[0])*1000/n
                assert abs(estimate-scalar)<=1e-12
                checks.append({"line":line,"mode":mode,"budget_percent":budget,
                               "new_captured":captured[0],"full27_captured":captured[1],
                               "scalar_loss_per1000":scalar,"maximum_point_error":abs(estimate-scalar)})
                row={"line":line,"mode":mode,"budget_percent":budget,
                     "n":n,"events":int(y.sum()),"new_raw_inputs":7 if line=="geography" else 2,
                     "loss_full27_minus_current_per1000":estimate,
                     "loss_lower95":float(lower),"loss_upper95":float(upper),
                     "valid_replicates":2000,"new_sample_sha256":source[0][2],
                     "full27_sample_sha256":source[1][2]}
                bounds.append(row)
                for delta in grid:
                    decisions.append({**row,"delta_per1000":delta,
                                      "strict_upper_less_than_delta":bool(upper<delta)})
    common=[]
    for mode in ["calibrated","raw"]:
        for budget in [10,20]:
            rows=[row for row in bounds if row["mode"]==mode and row["budget_percent"]==budget]
            passed=[delta for delta in grid if all(row["loss_upper95"]<delta for row in rows)]
            common.append({"mode":mode,"budget_percent":budget,
                           "first_common_grid_delta":passed[0] if passed else None,
                           "geography_upper95":rows[0]["loss_upper95"],
                           "temporal_upper95":rows[1]["loss_upper95"],
                           "interpretation":"First joint satisfying value on original0:.5:10grid; clinical margin not established; model selection unchanged"})
    pd.DataFrame(bounds).to_csv(OUT/"LOSS_BOUNDS.csv",index=False)
    pd.DataFrame(decisions).to_csv(OUT/"ALL_MARGIN_GRID_DECISIONS.csv",index=False)
    pd.DataFrame(common).to_csv(OUT/"FIRST_COMMON_GRID_VALUE.csv",index=False)
    e.atomic(OUT/"INDEPENDENT_SCALAR_POINT_CHECK.json",{
        "status":"PASS_LITERAL_SORTED_CAPTURE_AND_ALTERNATIVE_LOSS_ARITHMETIC",
        "checks":checks,"keyed_pair_bootstrap_samples":2000,
    })
    e.atomic(OUT/"NUMERICAL_ACCEPTANCE.json",{
        "status":"PASS_CURRENT_PRIMARY_ORIGINAL_LOSS_MARGIN_GRID_REVIEW_REQUIRED",
        "annex_sha256":e.sha(e.ROOT/"DEPENDENT_ANALYSES_ANNEX_V1.json"),
        "code_sha256":e.sha(__file__),"original_grid_and_strict_U_less_delta":True,
        "delta_used_for_feature_or_model_selection":False,"clinical_noninferiority_margin_defined":False,
        "old_manual9_first_common7_carried_forward":False,"new_predictive_fits":0,
        "files":{p.name:e.sha(p) for p in OUT.iterdir() if p.is_file() and p.name!="NUMERICAL_ACCEPTANCE.json"},
    })

if __name__=="__main__":
    main()


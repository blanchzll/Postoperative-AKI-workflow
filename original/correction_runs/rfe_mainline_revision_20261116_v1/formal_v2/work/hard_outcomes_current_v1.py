"""New primary score associations with existing recorded hard outcomes."""
from pathlib import Path
import sys
import os
import json
import fcntl
import traceback
import time
import importlib.util
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import engine as e
import pandas as pd

ORIGINAL=e.SOURCE.parent/"clinical_supplement_20261108_v1"
OUT=e.OUT/"hard_outcomes_current_v1"
CONTRACT=e.ROOT/"HARD_OUTCOMES_CURRENT_LOCK_V1.json"
spec=importlib.util.spec_from_file_location("qualified_original_observation_kernel",
                                          ORIGINAL/"code/analyze_observation_outcomes.py")
native=importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)

def public_predictions(line):
    path=e.OUT/"public_current_v1/contexts/INSPIRE_current/PRIVATE_DATA.csv"
    native.sha(path)
    data=pd.read_csv(path,dtype={"excel_row":str,"group_hash":str},float_precision="round_trip")
    data=data.rename(columns={"excel_row":"record_key","y":"y_scr"}).set_index("record_key")
    data["prob_calibrated"]=data["new_"+line+"_RF_RFE_oneSE"]
    return data

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for child in ["audit","private","results"]:
        (OUT/child).mkdir(exist_ok=True)
    with (OUT/"RUN.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        contract=json.loads(CONTRACT.read_text())
        for path,digest in contract["code_sha256"].items():assert e.sha(path)==digest
        public=e.OUT/"public_current_v1/NUMERICAL_ACCEPTANCE.json"
        assert e.sha(public)==contract["current_public_acceptance_sha256"]
        native.R=OUT
        native.CURRENT_PREDICTION_FILES={line:e.OUT/"evaluation/predictions"/line/"new_RF_RFE_oneSE/PREDICTIONS.csv"
                                         for line in ["geography","temporal"]}
        native.CURRENT_INPUT_COUNTS={"geography":7,"temporal":2}
        native.PUBLIC_PREDICTIONS=public_predictions
        kernel=Path(__file__).with_name("hard_outcomes_kernel_current_v1.py")
        exec(compile(kernel.read_text(),str(kernel),"exec"),native.__dict__)
        native.outcomes()
        native.save("audit/INPUT_HASHES.json",native.H)
        e.atomic(OUT/"NUMERICAL_ACCEPTANCE.json",{
            "status":"PASS_NEW_PRIMARY_RECORDED_HARD_OUTCOME_ASSOCIATIONS_REVIEW_REQUIRED",
            "contract_sha256":e.sha(CONTRACT),"new_predictive_fits":0,
            "Chinese_new_primary_routes":2,"public_new_primary_routes":2,
            "original_valid_Chinese_full27_rows_retained_separately":True,
            "withdrawn_public6_or_MIMIC_score_reuse":False,
            "RRT":"Accepted real acute postoperative flag in China, separate recorded-device marker in INSPIRE; incorporation and timing ambiguity retained",
            "LOS":"Descriptive association; geographic primary includes preoperative stay, structurally related to total LOS. Death competing risk not modelled.",
            "followup":"Recorded90day flags in China without verified full followup chronology; public index-admission recorded death only",
            "causal_effect_estimated":False,
            "files":{str(path.relative_to(OUT)):e.sha(path) for path in OUT.rglob("*.csv")},
            "scientific_review_pending":True,
        })

if __name__=="__main__":
    try:
        main()
    except Exception:
        e.atomic(OUT/"FAILURE.json",{"traceback":traceback.format_exc(),"time":time.time()})
        raise


"""Apply original clinical workload calculations to the new compact models."""
from pathlib import Path
import os
import sys
import json
import time
import traceback
import ast
import importlib.util
import fcntl

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import engine as e
import finalize_models as final
import locked_current_runtime as current
import evaluate_models
import numpy as np
import pandas as pd
import joblib

ORIGINAL=e.SOURCE.parent/"clinical_supplement_20261108_v1"
OUT=e.OUT/"clinical_current_v1"
CONTRACT=e.ROOT/"CLINICAL_CURRENT_LOCK_V1.json"
spec=importlib.util.spec_from_file_location("original_clinical_patient_kernel",
                                          ORIGINAL/"code/analyze_patient_policies.py")
native=importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
sys.path.insert(0,str(e.SOURCE/"work/selective_information_20261021_v1"))
import policy_core

ROUTES={}
PATH_MAP={}

def read(path):
    return json.loads(Path(path).read_text())

def make_routes():
    for line in ["geography","temporal"]:
        path,lock,_,_,_=current.load(line)
        reference=evaluate_models.old_reference(line,"preop","preop","full","reference_full27")
        prediction_path=e.OUT/"evaluation/predictions"/line/"new_RF_RFE_oneSE/PREDICTIONS.csv"
        base=pd.read_csv(prediction_path,dtype={"group_hash":str},float_precision="round_trip").set_index("excel_row",drop=False).sort_index()
        upgrade=pd.read_csv(reference["prediction_file"],dtype={"group_hash":str},float_precision="round_trip").set_index("excel_row",drop=False).loc[base.index]
        np.testing.assert_array_equal(base.y,upgrade.y)
        np.testing.assert_array_equal(base.group_hash,upgrade.group_hash)
        old_lock_path=next((e.SOURCE/"outputs/model_lock_20261022_v1/locked_routes"/line/"preop/preop/full/champion").glob("*/MODEL_LOCK.json"))
        up_lock=read(old_lock_path)
        base_development=pd.read_csv(lock["honest_development_raw_oof"]["path"],
                                     dtype={"group_hash":str},float_precision="round_trip")
        base_development["prob_calibrated"]=base_development.prob_calibrated_final_map
        up_development=pd.read_csv(up_lock["calibration_training_scores"]["path"],
                                   dtype={"group_hash":str},float_precision="round_trip")
        assert set(base_development.group_hash).isdisjoint(base.group_hash)
        assert set(up_development.group_hash).isdisjoint(base.group_hash)
        ROUTES[line]={"base":(lock,base,base_development),"upgrade":(up_lock,upgrade,up_development)}
        for ref in read(e.OUT/"policy_current_v1/SOURCE_POLICY_LOCK_ACCEPTANCE.json")["policies"]:
            manifest=read(ref["path"]);identity=manifest["identity"]
            if identity["line"]!=line:
                continue
            assert e.sha(ref["path"])==ref["sha256"]
            fraction,mode,kind=identity["upgrade_fraction"],identity["mode"],identity["kind"]
            mask=policy_core.upgrade_mask(base.prob_calibrated.to_numpy(),base.group_hash.astype(str),
                                          base.excel_row.astype(str),manifest["gate"],fraction,mode,kind=="random")
            mixture=policy_core.mix_predictions(base.prob_calibrated.to_numpy(),
                                                upgrade.prob_calibrated.to_numpy(),mask)
            calibration=joblib.load(manifest["calibrator"]["path"])
            calibrated=final.apply_calibration(calibration,mixture)
            data=base[["excel_row","group_hash","center","surgery_date","y"]].copy()
            data["upgraded"]=mask
            data["prob_raw_mixture"]=mixture
            data["prob_calibrated"]=calibrated
            directory=OUT/"private/policy_predictions"/line
            directory.mkdir(parents=True,exist_ok=True)
            filename=f"policy_{fraction}_{mode}_{kind}_PRIVATE.csv"
            data.to_csv(directory/filename,index=False)
            old_manifest=e.SOURCE/"outputs/selective_policy_lock_20261023_v1/locked_policies"/line/"preop"/str(fraction)/mode/kind/"POLICY_LOCK.json"
            PATH_MAP[str(old_manifest)]=Path(ref["path"])
            old_prediction=e.SOURCE/"outputs/formal_evaluation_20261023_v1"/(line+"_preop")/filename
            PATH_MAP[str(old_prediction)]=directory/filename

def guard_and_source():
    contract=read(CONTRACT)
    for path,digest in contract["code_sha256"].items():
        assert e.sha(path)==digest
    source=e.legacy.INPUT
    lock=read(source/"SOURCE_LOCK.json")
    assert e.sha(source/"SOURCE_LOCK.json")==e.contract()["source_lock_sha256"]
    for name,digest in lock["input_sha256"].items():
        assert e.sha(source/name)==digest
    return source

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for child in ["audit","private","results"]:
        (OUT/child).mkdir(exist_ok=True)
    with (OUT/"RUN.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard_and_source()
        make_routes()
        original_read=native.read
        original_json=native.js
        native.read=lambda path:original_read(PATH_MAP.get(str(path),Path(path)))
        native.js=lambda path:original_json(PATH_MAP.get(str(path),Path(path)))
        native.R=OUT
        native.audit_start=guard_and_source
        native.routes=lambda line,cohort,source:ROUTES[line]
        kernel=Path(__file__).with_name("clinical_patient_main_current_v1.py")
        code=kernel.read_text()
        assert e.sha(kernel)==read(CONTRACT)["code_sha256"][str(kernel)]
        exec(compile(code,str(kernel),"exec"),native.__dict__)
        native.main()
        files={}
        for path in (OUT/"results").glob("*.csv"):
            files[str(path.relative_to(OUT))]=e.sha(path)
        e.atomic(OUT/"NUMERICAL_ACCEPTANCE.json",{
            "status":"PASS_NEW_PRIMARY_CLINICAL_POLICY_CENTER_DAILY_LOW_RISK_CALCULATIONS_REVIEW_REQUIRED",
            "contract_sha256":e.sha(CONTRACT),"affected_contexts":2,
            "source_predictions_and_policy_locks_frozen_before_clinical_metrics":True,
            "bootstrap":"Original unstratified patient-group multinomial2000seed20261108, original context indices0/2; differs from main hospital-stratified stream",
            "daily":"Original surgery-date indexed potential requests and7day block descriptive bootstrap; actual release,arrival,staff allocation and completed work unknown",
            "cost":"Original hypothetical ratios0/.05/.1/.25 and time grid; BMI and derived field dependencies must be acknowledged",
            "unchanged_paired27to38":"Original accepted paired rows retained separately, not recomputed",
            "new_predictive_fits":0,"files":files,"final_scientific_review_pending":True,
        })

if __name__=="__main__":
    try:
        main()
    except Exception:
        e.atomic(OUT/"FAILURE.json",{"traceback":traceback.format_exc(),"time":time.time()})
        raise


"""Qualify new required INSPIRE fields and score frozen primary pipelines."""
from pathlib import Path
import sys
import os
import json
import hashlib
import time
import resource
import fcntl
import traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e
import locked_current_runtime as current
import statistics_core as stats
import evaluate_models as evaluation
import numpy as np
import pandas as pd

OUT = e.OUT / "public_current_v1"
SOURCE = Path("/restricted/physionet.org/files/inspire/1.4.2")
EXISTING = e.SOURCE / "outputs/public_eligibility_refinement_20261022_v1"
CONTRACT = e.ROOT / "PUBLIC_CURRENT_LOCK_V1.json"

def read(path):
    return json.loads(Path(path).read_text())

def prepare():
    contract = read(CONTRACT)
    for path, digest in contract["code_sha256"].items():
        assert e.sha(path) == digest
    for path, digest in contract["source_sha256"].items():
        assert e.sha(path) == digest
    metadata = pd.read_csv(EXISTING / "PRIVATE_COMMON6_METADATA.csv", dtype={"record_key": str})
    six = pd.read_csv(EXISTING / "PRIVATE_COMMON6_FEATURES.csv",
                      dtype={"record_key": str, "group_hash": str}, float_precision="round_trip")
    assert len(metadata) == 6043 and metadata.subject_id.is_unique
    assert int(metadata.y_scr.sum()) == 253
    source = metadata.merge(six, on="record_key", validate="one_to_one")
    operations = pd.read_csv(SOURCE / "operations.csv.gz",
                              usecols=["op_id", "subject_id", "opdate", "admission_time",
                                       "opstart_time", "height", "weight"])
    source = source.merge(operations, on=["op_id", "subject_id"], how="left", validate="one_to_one")
    for column in ["opdate", "admission_time", "opstart_time", "height", "weight"]:
        source[column] = pd.to_numeric(source[column], errors="coerce")
    for column in ["opdate", "admission_time"]:
        observed = source[column].dropna()
        assert observed.mod(1440).eq(0).all(), column
    days = (source.opdate - source.admission_time) / 1440
    valid_dates = days.notna() & days.ge(0) & np.isclose(days.fillna(0), np.round(days.fillna(0)))
    source["PreopHospitalDays"] = days.where(valid_dates)
    valid_size = source.height.gt(0) & source.weight.gt(0)
    source["BMI"] = (source.weight / (source.height / 100)**2).where(valid_size)
    source["preop_calendar_anomaly"] = days.notna() & ~valid_dates
    source["opstart_outside_operation_date"] = (
        source.opstart_time.notna() & source.opdate.notna()
        & ((source.opstart_time < source.opdate) | (source.opstart_time >= source.opdate + 1440))
    )
    by_subject = source.set_index("subject_id")["opstart_time"]
    kept = []
    for chunk in pd.read_csv(SOURCE / "labs.csv.gz", chunksize=200000):
        selected = chunk.subject_id.isin(by_subject.index) & chunk.item_name.eq("glucose")
        glucose = chunk.loc[selected, ["subject_id", "chart_time", "value"]].copy()
        if not len(glucose):
            continue
        glucose["chart_time"] = pd.to_numeric(glucose.chart_time, errors="coerce")
        glucose["value"] = pd.to_numeric(glucose.value, errors="coerce")
        operation_time = glucose.subject_id.map(by_subject)
        eligible = (np.isfinite(glucose.chart_time) & np.isfinite(glucose.value)
                    & glucose.value.gt(0) & glucose.chart_time.ge(operation_time - 43200)
                    & glucose.chart_time.lt(operation_time))
        kept.append(glucose.loc[eligible])
    glucose = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(
        columns=["subject_id", "chart_time", "value"])
    glucose.to_csv(OUT / "PRIVATE_PREOPERATIVE_GLUCOSE_OBSERVATIONS.csv.gz",
                   index=False, compression="gzip")
    values = {}
    times = {}
    conflicts = []
    for subject, group in glucose.groupby("subject_id"):
        last = float(group.chart_time.max())
        unique = group.loc[group.chart_time.eq(last), "value"].unique()
        times[subject] = last
        if len(unique) == 1:
            values[subject] = float(unique[0]) * .05551
        else:
            conflicts.append(int(subject))
    source["PreopGlucose"] = source.subject_id.map(values)
    source["glucose_source_time"] = source.subject_id.map(times)
    source["glucose_latest_conflict"] = source.subject_id.isin(conflicts)
    inputs = ["Age", "PreopHospitalDays", "BMI", "PreopAlb", "PreopBUN", "PreopCr", "PreopGlucose"]
    assert source.group_hash.is_unique and source.record_key.is_unique
    assert set(source.record_key) == set(metadata.record_key)
    report = {
        "status": "PASS_CURRENT_REQUIRED_FIELDS_SOURCE_MAPPING_ONLY",
        "source_cohort": 6043, "events": 253, "patient_groups": 6043,
        "new_patients_or_endpoints": 0,
        "units": {"BMI": "kg/m2 derived from released weight kg and height cm",
                  "PreopHospitalDays": "Released operation calendar date minus released admission calendar date,1440minutes/day",
                  "PreopGlucose": "mmol/L,mg/dL times0.05551; no additional rounding"},
        "preop_days_scope": "Uses opdate and admission_time. Total postoperative length of stay is never substituted. Released date-axis anonymization and occasional source clock disagreement are retained.",
        "BMI_scope": "Derived from provider-quantized height/weight; agreement with unquantized individual BMI is not established.",
        "ordinary_missing_counts": {name: int(source[name].isna().sum()) for name in inputs},
        "glucose_last_time_conflicts": len(conflicts),
        "preop_calendar_date_anomalies": int(source.preop_calendar_anomaly.sum()),
        "operation_start_vs_recorded_date_disagreements": int(source.opstart_outside_operation_date.sum()),
        "provider_age_and_laboratory_quantization_retained": True,
        "case_key_group_date_endpoint_never_predictors": True,
        "actual_label": "Existing recorded postoperative SCr endpoint, distinct from adjudicated Chinese clinical AKI",
        "source_only_imputation_required": True, "new_public_target_fitting": False,
        "code_sha256": e.sha(__file__), "contract_sha256": e.sha(CONTRACT),
    }
    source.to_csv(OUT / "PRIVATE_QUALIFIED_CURRENT_SOURCE.csv", index=False)
    e.atomic(OUT / "SOURCE_MAPPING_ACCEPTANCE.json", report)
    return source

def make_context(source):
    result = source[["record_key", "group_hash", "y_scr"]].rename(
        columns={"record_key": "excel_row", "y_scr": "y"})
    result["center"] = "INSPIRE"
    models = []
    keys = ["INSPIRE|" + str(group) + "|" + str(record)
            for group, record in zip(result.group_hash, result.excel_row)]
    for line in ["geography", "temporal"]:
        path, lock, bundle, calibration, definition = current.load(line)
        frame = source.loc[:, lock["input_columns"]].copy()
        raw, calibrated = current.predict(bundle, calibration, frame, keys)
        for index in range(5):
            single = current.predict(bundle, calibration, frame.iloc[index:index + 1], keys[index:index + 1])
            np.testing.assert_allclose([single[0][0], single[1][0]],
                                       [raw[index], calibrated[index]], rtol=0, atol=1e-12)
        name = "new_" + line + "_RF_RFE_oneSE"
        result[name] = calibrated
        result[name + "__raw"] = raw
        models.extend([
            {"name": name, "family": lock["family"], "raw_count": lock["actual_input_count"],
             "thresholds": lock["training_thresholds"], "rank_only": False,
             "lock": str(path), "lock_sha256": e.sha(path)},
            {"name": name + "__raw", "family": lock["family"], "raw_count": lock["actual_input_count"],
             "thresholds": {}, "rank_only": False,
             "lock": str(path), "lock_sha256": e.sha(path)},
        ])
    # Same original hospital-patient sampler, one center with6043 unique groups.
    result = result.sort_values(["center", "group_hash", "excel_row"]).reset_index(drop=True)
    rng = np.random.default_rng(20261017)
    weights = np.stack([np.bincount(rng.integers(0, len(result), len(result)), minlength=len(result))
                        for draw in range(2000)]).astype(np.int16)
    context_dir = OUT / "contexts/INSPIRE_current"
    context_dir.mkdir(parents=True, exist_ok=True)
    data_path = context_dir / "PRIVATE_DATA.csv"
    weight_path = context_dir / "WEIGHTS_PRIVATE.npz"
    result.to_csv(data_path, index=False)
    np.savez_compressed(weight_path, weights=weights)
    context = {
        "context": "INSPIRE_current", "n": len(result), "events": int(result.y.sum()),
        "patient_groups": result.group_hash.nunique(),
        "data": str(data_path), "data_sha256": e.sha(data_path),
        "weights": str(weight_path), "weights_sha256": e.sha(weight_path),
        "resample_weight_sha256": hashlib.sha256(weights.astype("<i8").tobytes()).hexdigest(),
        "models": models, "fixed_original_cohort": True,
    }
    e.atomic(context_dir / "INPUTS.json", context)
    e.atomic(OUT / "CONTEXTS.json", [context])
    e.atomic(OUT / "PREDICTION_ACCEPTANCE.json", {
        "status": "PASS_TWO_FIXED_PRIMARY_SOURCE_PIPELINES_ON_UNCHANGED6043_RECORDS",
        "new_fits": 0, "model_source_locks": {model["name"]:model["lock_sha256"] for model in models},
        "data_sha256": context["data_sha256"],
        "weights_sha256": context["weights_sha256"],
        "resample_weight_sha256": context["resample_weight_sha256"],
        "new_cohort_or_endpoint": False, "public_outcomes_used_for_model_or_calibration": False,
    })
    return context

def block(task):
    evaluation.OUT = OUT
    return evaluation.sample_block(task)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "RUN.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        e.atomic(OUT / "STATUS.json", {"phase": "QUALIFY_FIELDS_ON_FROZEN_PUBLIC_COHORT"})
        source = prepare()
        context = make_context(source)
        tasks = [(context, model, start, min(start + 50, 2000))
                 for model in context["models"] for start in range(0, 2000, 50)]
        snapshot = e.legacy.resource_snapshot()
        available = int(snapshot["available_bytes"])
        headroom = max(4 * 1024**3, int(.25 * available))
        workers = min(len(os.sched_getaffinity(0)), max(1, (available - headroom - 2 * 1024**3) // (512 * 1024**2)))
        assert available - headroom > 3 * 1024**3
        e.atomic(OUT / "OWNER.json", {"pid": os.getpid(), "unit":os.environ.get("AKI_UNIT_NAME"),
                                     "workers":int(workers), "resources":snapshot, "time":time.time()})
        done = []
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=mp.get_context("spawn")) as pool:
            for future in as_completed([pool.submit(block, task) for task in tasks]):
                done.append(future.result())
                e.atomic(OUT / "STATUS.json", {"phase":"PUBLIC_FIXED_PREDICTION_BOOTSTRAP",
                                              "accepted":len(done), "total":len(tasks)})
        evaluation.OUT = OUT
        evaluation.aggregate([context])
        e.atomic(OUT / "NUMERICAL_ACCEPTANCE.json", {
            "status":"PASS_CURRENT7_AND2_PUBLIC_PREDICTIONS_AND2000PATIENT_INTERVALS_REVIEW_REQUIRED",
            "source_mapping_sha256":e.sha(OUT/"SOURCE_MAPPING_ACCEPTANCE.json"),
            "prediction_acceptance_sha256":e.sha(OUT/"PREDICTION_ACCEPTANCE.json"),
            "statistics_acceptance_sha256":e.sha(OUT/"EVALUATION_ACCEPTANCE.json"),
            "withdrawn6inputRF_or_MIMIC_scores_reused":False, "new_predictive_fits":0,
            "clock_availability_and_endpoint_limits_required":True,
        })
        e.atomic(OUT / "STATUS.json", {"phase":"NUMERICAL_COMPLETE_INDEPENDENT_SCIENTIFIC_REVIEW_REQUIRED"})

if __name__ == "__main__":
    try:
        main()
    except Exception:
        e.atomic(OUT/"FAILURE.json", {"traceback":traceback.format_exc(), "time":time.time()})
        raise


"""Original conditional fixed-choice bootstrap for the new two primary models."""
from pathlib import Path
import os
import sys
import json
import time
import gc
import math
import fcntl
import traceback
import resource
import importlib.util
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e
import locked_current_runtime as current
import numpy as np
import pandas as pd
import joblib

ORIGINAL_CODE = e.SOURCE / "work/conditional_stability_20261024_v1/stability.py"
specification = importlib.util.spec_from_file_location("original_stability_math", ORIGINAL_CODE)
native = importlib.util.module_from_spec(specification)
specification.loader.exec_module(native)
OUT = e.OUT / "conditional_stability_current_v1"
CONTRACT = e.ROOT / "CONDITIONAL_STABILITY_CURRENT_LOCK_V1.json"

def read(path):
    return json.loads(Path(path).read_text())

def guard():
    contract = read(CONTRACT)
    for path, digest in contract["code_sha256"].items():
        assert e.sha(path) == digest
    for path, digest in contract["model_locks"].items():
        assert e.sha(path) == digest
    return contract

def one_replicate(task):
    line, replicate = task
    guard()
    frame, meta, lock_path, lock, bundle, calibration, definition = current.development(line)
    signature = {
        "contract": e.sha(CONTRACT), "line": line, "replicate": replicate,
        "lock_sha256": e.sha(lock_path), "bootstrap_seed": 20261023,
    }
    target = OUT / "replicates" / line / f"{replicate:03d}"
    target.mkdir(parents=True, exist_ok=True)
    if e.qualified(target, signature):
        return str(target)
    started = time.time()
    indices, groups = native.draw_indices(meta, replicate)
    sampled_meta = meta.iloc[indices].reset_index(drop=True)
    sampled_frame = frame.iloc[indices].reset_index(drop=True)
    np.savez_compressed(target / "DRAW_PRIVATE.npz", indices=indices, groups=groups)
    try:
        folds = native.grouped_folds(sampled_meta)
    except native.InvalidSample as error:
        e.atomic(target / "COMPLETE.json", {
            "signature": signature, "status": "INVALID_PLANNED_SAMPLE_RETAINED_NO_REPLACEMENT",
            "reason": str(error), "files": {"DRAW_PRIVATE.npz": e.sha(target / "DRAW_PRIVATE.npz")},
        })
        return str(target)
    definitions = {lock["family"]: definition}
    oof = np.full(len(sampled_meta), np.nan)
    fold_identity = np.full(len(sampled_meta), -1)
    audit = []
    for fold, (training, validation) in enumerate(folds):
        training_meta = sampled_meta.iloc[training].reset_index(drop=True)
        validation_meta = sampled_meta.iloc[validation].reset_index(drop=True)
        validation_keys = native.rt.keys(validation_meta)
        unique = np.flatnonzero(~pd.Series(validation_keys).duplicated().to_numpy())
        key_position = {validation_keys[position]: index for index, position in enumerate(unique)}
        inverse = [key_position[key] for key in validation_keys]
        probability = native.fit_flow(
            lock, definitions, sampled_frame.iloc[training].reset_index(drop=True), training_meta,
            sampled_frame.iloc[validation].iloc[unique].reset_index(drop=True),
            validation_meta.iloc[unique].reset_index(drop=True), target / f"fold_{fold}",
            {**signature, "train_indices": e.digest(training.tolist()),
             "validation_indices": e.digest(validation.tolist()), "fold": fold},
        )
        oof[validation] = probability[inverse]
        fold_identity[validation] = fold
        assert set(training_meta.group_hash).isdisjoint(validation_meta.group_hash)
        audit.append({"fold": fold, "training_n": len(training), "validation_n": len(validation),
                      "patient_overlap": 0, "training_groups_sha256": e.digest(sorted(set(training_meta.group_hash))),
                      "validation_groups_sha256": e.digest(sorted(set(validation_meta.group_hash)))})
    assert np.isfinite(oof).all()
    assert pd.DataFrame({"group": sampled_meta.group_hash, "fold": fold_identity}).groupby("group")["fold"].nunique().eq(1).all()
    fitted_calibration = native.calibrator(pd.DataFrame({"y": sampled_meta.y, "prob_raw": oof}))
    joblib.dump(fitted_calibration, target / "calibrator.joblib", compress=3)
    reference_raw, reference_calibrated = current.predict(
        bundle, calibration, frame, e.legacy.keys(meta))
    raw = native.fit_flow(
        lock, definitions, sampled_frame, sampled_meta, frame, meta, target / "full",
        {**signature, "scope": "conditional_full_bootstrap_predict_development_reference"}, True,
    )
    calibrated = native.apply_calibration(fitted_calibration, raw)
    calibrated_oof = native.apply_calibration(fitted_calibration, oof)
    cuts = native.rt.thresholds(sampled_meta.y, calibrated_oof)
    metrics = {
        "raw_MAD_vs_fixed_primary": float(np.mean(np.abs(raw - reference_raw))),
        "calibrated_MAD_vs_fixed_primary": float(np.mean(np.abs(calibrated - reference_calibrated))),
    }
    for key, threshold in lock["training_thresholds"].items():
        if key.startswith("training_") and isinstance(threshold, (int, float)):
            metrics[key + "_fixed_cut_flip"] = float(np.mean((calibrated >= threshold) !=
                                                            (reference_calibrated >= threshold)))
            metrics[key + "_refit_cut_flip"] = float(np.mean((calibrated >= cuts[key]) !=
                                                            (reference_calibrated >= threshold)))
    for fraction in [.1, .2]:
        current_top = native.top(calibrated, meta, fraction)
        reference_top = native.top(reference_calibrated, meta, fraction)
        metrics[f"top{int(fraction * 100)}_overlap_fraction"] = len(current_top & reference_top) / len(reference_top)
    np.savez_compressed(
        target / "PREDICTIONS_PRIVATE.npz", excel_row=meta.excel_row.to_numpy(),
        raw=raw, calibrated=calibrated, OOF_raw=oof, OOF_fold=fold_identity,
        bootstrap_excel_row=sampled_meta.excel_row.to_numpy(),
    )
    e.atomic(target / "RESULT.json", {
        "metrics": metrics, "refitted_training_thresholds": cuts, "fold_audit": audit,
        "bootstrap_records": len(sampled_meta), "bootstrap_events": int(sampled_meta.y.sum()),
        "fixed_feature_set_family_hyperparameters": True,
        "selection_repeated": False, "development_reference_overlaps_training": True,
        "unbiased_validation_performance": False,
    })
    files = ["DRAW_PRIVATE.npz", "PREDICTIONS_PRIVATE.npz", "RESULT.json", "calibrator.joblib"]
    e.atomic(target / "COMPLETE.json", {
        "signature": signature, "status": "PASS_CONDITIONAL_CURRENT_PRIMARY_REFIT",
        "files": {name: e.sha(target / name) for name in files},
        "fold_receipts": {str(fold): e.sha(target / f"fold_{fold}/COMPLETE.json") for fold in range(3)},
        "full_receipt_sha256": e.sha(target / "full/COMPLETE.json"),
        "seconds": time.time() - started,
        "peak_RSS_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    })
    del bundle, frame, meta, sampled_frame, sampled_meta
    gc.collect()
    return str(target)

def aggregate():
    rows = []
    for line in ["geography", "temporal"]:
        valid = []
        invalid = []
        for replicate in range(200):
            target = OUT / "replicates" / line / f"{replicate:03d}"
            assert e.qualified(target)
            receipt = read(target / "COMPLETE.json")
            if receipt["status"].startswith("INVALID"):
                invalid.append({"replicate": replicate, "reason": receipt["reason"]})
                continue
            result = read(target / "RESULT.json")
            valid.append(result["metrics"])
            rows.append({"line": line, "replicate": replicate, **result["metrics"],
                         "bootstrap_n": result["bootstrap_records"],
                         "bootstrap_events": result["bootstrap_events"]})
        summary = []
        if valid:
            frame = pd.DataFrame(valid)
            for metric in frame:
                values = frame[metric].to_numpy()
                lower, median, upper = np.quantile(values, [.025, .5, .975])
                summary.append({"line": line, "metric": metric, "mean": float(values.mean()),
                                "median": float(median), "p2_5": float(lower), "p97_5": float(upper),
                                "valid_replicates": len(valid), "planned_replicates": 200})
        pd.DataFrame(summary).to_csv(OUT / f"{line}_CONDITIONAL_STABILITY.csv", index=False)
        e.atomic(OUT / f"{line}_INVALID_SAMPLES.json", invalid)
    pd.DataFrame(rows).to_csv(OUT / "ALL_REPLICATE_METRICS.csv", index=False)
    e.atomic(OUT / "NUMERICAL_ACCEPTANCE.json", {
        "status": "PASS400_CURRENT_CONDITIONAL_REFITS_REVIEW_REQUIRED",
        "contract_sha256": e.sha(CONTRACT), "planned_replicates": 400,
        "feature_selection_uncertainty": "Five honest outer-selection pathways reported separately",
        "reference_scope": "Development fixed-choice sensitivity, reference overlaps training",
        "original2000stability_replicates_retrained": False,
        "files": {p.name: e.sha(p) for p in OUT.glob("*.csv")},
    })

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    guard()
    with (OUT / "RUN.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if "--pilot" in sys.argv:
            pilot = []
            for line in ["geography", "temporal"]:
                target = Path(one_replicate((line, 0)))
                pilot.append({"line": line, **read(target / "COMPLETE.json")})
            e.atomic(OUT / "PILOT_ACCEPTANCE.json", {
                "status": "PASS_TWO_ACTUAL_FIRST_REPLICATES_REUSED", "tasks": pilot,
                "contract_sha256": e.sha(CONTRACT),
            })
            return
        assert read(OUT / "PILOT_ACCEPTANCE.json")["status"].startswith("PASS")
        snapshot = e.legacy.resource_snapshot()
        available = int(snapshot["available_bytes"])
        headroom = max(4 * 1024**3, int(.25 * available))
        pilot_peak = max(row["peak_RSS_bytes"] for row in read(OUT / "PILOT_ACCEPTANCE.json")["tasks"])
        worker_reserve = max(512 * 1024**2, math.ceil(pilot_peak * 1.75))
        workers = min(len(os.sched_getaffinity(0)),
                      max(1, (available - headroom - 3 * 1024**3) // worker_reserve))
        assert available - headroom - 3 * 1024**3 >= worker_reserve
        tasks = [(line, replicate) for replicate in range(200) for line in ["geography", "temporal"]]
        e.atomic(OUT / "OWNER.json", {
            "pid": os.getpid(), "start_ticks": int(Path("/proc/self/stat").read_text().split(") ", 1)[1].split()[19]),
            "unit": os.environ.get("AKI_UNIT_NAME"), "workers": int(workers),
            "worker_reserve_bytes": worker_reserve, "resources": snapshot, "time": time.time(),
        })
        done = []
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(one_replicate, task) for task in tasks]
            for future in as_completed(futures):
                done.append(future.result())
                e.atomic(OUT / "STATUS.json", {"phase": "CONDITIONAL_REFITS",
                                              "accepted": len(done), "total": len(tasks)})
        aggregate()
        e.atomic(OUT / "STATUS.json", {"phase": "NUMERICAL_COMPLETE_REVIEW_REQUIRED",
                                      "accepted": 400, "total": 400})

if __name__ == "__main__":
    try:
        main()
    except Exception:
        e.atomic(OUT / "FAILURE.json", {"traceback": traceback.format_exc(), "time": time.time()})
        raise


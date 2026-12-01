"""Current-primary subgroup, endpoint, workload and recorded-window dependencies."""
from pathlib import Path
import os
import sys
import json
import hashlib
import time
import fcntl
import traceback
import resource
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e
import numpy as np
import pandas as pd
import joblib
sys.path.insert(0, str(e.SOURCE / "work/stratified_evaluation_20261023_v1"))
import stratified as native
sys.path.insert(0, str(e.SOURCE / "work/decision_workload_20261024_v1"))
import decision_math as decision
from threadpoolctl import threadpool_limits

OUT = e.OUT / "dependent_evaluations_current_v1"
CONTRACT = e.ROOT / "DEPENDENT_EVALUATIONS_CURRENT_LOCK_V1.json"
KINDS = list(native.KINDS) + ["ALT_observed_missing", "stage1", "stage2", "stage3", "stage2_3"]
BASE = "new_RF_RFE_oneSE"
FULL = "reference_full27"

def read(path):
    return json.loads(Path(path).read_text())

def check():
    contract = read(CONTRACT)
    for key in ["code_sha256", "input_sha256"]:
        for path, digest in contract[key].items():
            assert e.sha(path) == digest, path

def load(line):
    directory = e.OUT / "evaluation/contexts" / (line + "_preop")
    manifest = read(directory / "INPUTS.json")
    assert e.sha(manifest["data"]) == manifest["data_sha256"]
    data = pd.read_csv(manifest["data"], dtype={"group_hash": str}, float_precision="round_trip")
    frame = pd.read_csv(native.base.SOURCE / "preop_preop_features.csv",
                        dtype={k: "string" for k in ["Sex", "Diabetes", "TumorSite"]},
                        float_precision="round_trip").set_index("excel_row").loc[data.excel_row]
    predictions = {name: data[name].to_numpy() for name in [BASE, FULL]}
    thresholds = {ref["name"]: ref["thresholds"] for ref in manifest["models"]
                  if ref["name"] in predictions}
    policies = {}
    for ref in read(e.OUT / "policy_current_v1/SOURCE_POLICY_LOCK_ACCEPTANCE.json")["policies"]:
        lock = read(ref["path"])
        identity = lock["identity"]
        if identity["line"] != line:
            continue
        assert e.sha(ref["path"]) == ref["sha256"]
        assert e.sha(lock["calibrator"]["path"]) == lock["calibrator"]["sha256"]
        name = f"policy_{identity['upgrade_fraction']}_{identity['mode']}_{identity['kind']}"
        policies[name] = {"lock": lock, "base": BASE, "upgrade": FULL,
                          "calibrator": joblib.load(lock["calibrator"]["path"])}
        thresholds[name] = lock["training_thresholds"]
    comparisons = [(FULL, BASE)]
    for name, item in policies.items():
        comparisons.extend([(name, BASE), (name, FULL)])
        identity = item["lock"]["identity"]
        if identity["mode"] == "capacity" and identity["kind"] == "selective":
            comparisons.append((name, f"policy_{identity['upgrade_fraction']}_capacity_random"))
    assert len(policies) == 6
    return data, frame, predictions, thresholds, policies, comparisons

def write_result(directory, result):
    e.atomic(directory / "EVALUATION.json", result)
    for key, filename in [("point", "POINT.csv"), ("intervals", "INTERVALS.csv"),
                          ("paired_differences", "PAIRED_DIFFERENCES.csv")]:
        point = result[key]
        if isinstance(point, dict):
            point = [dict(model=name, **values) for name, values in point.items()]
        pd.DataFrame(point).to_csv(directory / filename, index=False)
    e.atomic(directory / "RESAMPLING_RECEIPT.json", result["receipt"])

def worker(job):
    check()
    category, line, kind = job
    directory = OUT / category / line / kind
    directory.mkdir(parents=True, exist_ok=True)
    signature = {"contract_sha256": e.sha(CONTRACT), "job": list(job)}
    complete = directory / "COMPLETE.json"
    if complete.exists():
        receipt = read(complete)
        assert receipt["signature"] == signature
        for filename, digest in receipt["files"].items():
            assert e.sha(directory / filename) == digest
        return receipt
    begin = time.time()
    meta, frame, predictions, thresholds, policies, comparisons = load(line)
    groups = meta.group_hash.astype(str).tolist()
    records = meta.excel_row.astype(str).tolist()
    centers = meta.center.astype(str).tolist()
    with threadpool_limits(limits=1):
        if category == "subgroups":
            stage = meta.stage.to_numpy(dtype=int)
            assert np.array_equal(stage > 0, meta.y.to_numpy() == 1)
            if kind == "ALT_observed_missing":
                levels = np.where(pd.to_numeric(frame.PreopALT, errors="coerce").isna(),
                                  "ALT_missing", "ALT_observed")
                target = stage >= 2
            elif kind.startswith("stage"):
                levels = np.repeat("whole_evaluation_population", len(meta))
                target = stage >= 2 if kind == "stage2_3" else stage == int(kind[-1])
            else:
                levels = native.labels(kind, meta, frame)
                target = stage >= 2
            result = native.evaluate(meta.y.to_numpy(), predictions, groups, records, centers,
                                     policies, thresholds, levels, target, comparisons, replicates=2000)
            expected = read(e.SOURCE / "outputs/stratified_evaluation_20261023_v1" /
                            (line + "_preop") / "age/RESAMPLING_RECEIPT.json")
            assert result["receipt"]["resample_weight_sha256"] == expected["resample_weight_sha256"]
            write_result(directory, result)
            if kind.startswith("stage"):
                # Preserve full-population audit. Display only severity-capture fields.
                for key, name in [("point", "STAGE_CAPTURE_POINT.csv"),
                                  ("intervals", "STAGE_CAPTURE_INTERVALS.csv"),
                                  ("paired_differences", "STAGE_CAPTURE_DIFFERENCES.csv")]:
                    rows = []
                    for row in result[key]:
                        if "metric" in row and "severe" not in row["metric"]:
                            continue
                        selected = row if "metric" in row else {
                            k: v for k, v in row.items()
                            if k in ["model", "level", "n", "events", "severe_events"] or "severe" in k}
                        selected = {k.replace("severe", "target_stage"): v for k, v in selected.items()}
                        if "metric" in selected:
                            selected["metric"] = selected["metric"].replace("severe", "target_stage")
                        rows.append(dict(selected, capture_target=kind,
                                         prediction_target="any_AKI_fixed_risk"))
                    pd.DataFrame(rows).to_csv(directory / name, index=False)
        elif category == "endpoint":
            path = e.SOURCE / "outputs/cohort_v2_rrt_days_20261017/REMAINING_NUMERIC_LABEL_REVIEW_CANDIDATES.csv"
            candidates = pd.read_csv(path, dtype={"group_hash": str})
            assert len(candidates) == 34 and candidates.y.eq(1).all()
            assert not candidates.acute_postop_RRT_confirmed.eq(True).any()
            affected = meta.excel_row.isin(candidates.excel_row)
            pairs = meta.loc[affected].set_index("excel_row").group_hash
            assert pairs.equals(candidates.set_index("excel_row").loc[pairs.index, "group_hash"])
            keep = ~affected if kind == "exclude_relative_SCr_additions" else np.ones(len(meta), bool)
            selected = meta.loc[keep].reset_index(drop=True)
            if kind == "recorded_clinical_RRT_only":
                selected.loc[selected.excel_row.isin(candidates.excel_row), "y"] = 0
            result = native.base.module("native_endpoint_stats", e.SOURCE / "work/formal_evaluation_20261023_v1/evaluation_stats.py").evaluate(
                selected.y.to_numpy(), {k: v[keep] for k, v in predictions.items()},
                selected.group_hash.astype(str).tolist(), selected.excel_row.astype(str).tolist(),
                selected.center.astype(str).tolist(), policies, comparisons, replicates=2000, seed=20261017)
            write_result(directory, result)
            e.atomic(directory / "SCENARIO_LOCK.json", {
                "original_n": len(meta), "original_events": int(meta.y.sum()),
                "affected_n": int(affected.sum()), "n": len(selected), "events": int(selected.y.sum()),
                "training_labels_and_frozen_models_unchanged": True,
                "scope": "Fixed-prediction outcome-definition sensitivity; no redevelopment or clinical re-adjudication"})
        else:
            raise ValueError(category)
    files = {p.name: e.sha(p) for p in directory.iterdir() if p.is_file() and p.name != "COMPLETE.json"}
    receipt = {"status": "PASS_CURRENT_FIXED_MODEL_DEPENDENCY_NUMERICAL_REVIEW_REQUIRED",
               "signature": signature, "files": files, "seconds": time.time() - begin,
               "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               "new_predictive_fits": 0}
    e.atomic(complete, receipt)
    return receipt

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "RUN.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check()
        jobs = [("subgroups", line, kind) for line in ["geography", "temporal"] for kind in KINDS]
        jobs += [("endpoint", line, kind) for line in ["geography", "temporal"]
                 for kind in ["exclude_relative_SCr_additions", "recorded_clinical_RRT_only"]]
        # First actual complete job qualifies peak usage and remains an accepted checkpoint.
        pilot = worker(jobs[0])
        available = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines()
                             if s.startswith('MemAvailable:'))) * 1024
        reserve = max(4 * 2**30, int(.25 * available))
        per_worker = max(512 * 2**20, 2 * pilot["peak_rss_bytes"])
        workers = min(len(jobs) - 1, len(os.sched_getaffinity(0)),
                      int((available - reserve) // per_worker), int(22 * 2**30 // per_worker))
        assert workers >= 1
        e.atomic(OUT / "RESOURCE_ALLOCATION.json", {
            "available_bytes": available, "OS_reserve": reserve,
            "measured_pilot_rss": pilot["peak_rss_bytes"], "worker_reservation": per_worker,
            "workers": workers, "memory_unit_ceiling": 24 * 2**30,
            "qualified_original_CPU_kernels": True})
        completed = [jobs[0]]
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
            pending = {pool.submit(worker, job): job for job in jobs[1:]}
            for future in as_completed(pending):
                future.result()
                completed.append(pending[future])
                e.atomic(OUT / "STATUS.json", {"state": "RUNNING", "completed": len(completed),
                                               "total": len(jobs), "pid": os.getpid()})
        refs = {str(OUT / a / b / c / "COMPLETE.json"): e.sha(OUT / a / b / c / "COMPLETE.json")
                for a, b, c in jobs}
        e.atomic(OUT / "NUMERICAL_ACCEPTANCE.json", {
            "status": "PASS_22_CURRENT_PRIMARY_SUBGROUP_AND4_ENDPOINT_TASKS_REVIEW_REQUIRED",
            "contract_sha256": e.sha(CONTRACT), "receipts": refs, "new_model_fits": 0,
            "original_paired27_38_subgroups_retained": True,
            "no_ALT_normal_cutoff_created": True, "whole_population_first_allocation": True,
            "all_positive_severity_AUROC_claimed": False})
        e.atomic(OUT / "STATUS.json", {"state": "NUMERICAL_COMPLETE", "completed": len(jobs),
                                       "total": len(jobs), "owned_workers": 0})

if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        e.atomic(OUT / "FAILURE.json", {"traceback": traceback.format_exc()})
        raise

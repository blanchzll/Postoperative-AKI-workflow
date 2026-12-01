
"""Engineering qualification and baseline byte protection before formal execution."""
from pathlib import Path
import sys
import json
import os
import hashlib
import datetime
import time
import subprocess
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e

def protect_baseline():
    project = e.SOURCE.parents[1]
    paths = set()
    for directory in [
        project / "writing_runs/anti_defensive_humanizer_20261116_v16",
        project / "writing_runs/author_comments_20261116_v17/inputs",
        e.SOURCE / "outputs/v4_development_inputs_20261018"
    ]:
        assert directory.is_dir(), str(directory)
        paths.update(p for p in directory.rglob("*") if p.is_file())
    for directory in [
        e.SOURCE / "work/formal_development_20261018_v1",
        e.SOURCE / "work/model_lock_20261022_v1",
        e.SOURCE / "work/ensemble_calibration_20261020_v1",
        e.SOURCE / "work/v2_stable_imputation_20261017",
        e.SOURCE / "work/python_six_outcomes_20261017"
    ]:
        paths.update(directory.glob("*.py"))
    for path in (e.SOURCE / "outputs/model_lock_20261022_v1/locked_routes").rglob("MODEL_LOCK.json"):
        paths.add(path)
        lock = json.loads(path.read_text())
        for item in list(lock["base_components"].values()) + [lock.get("calibrator"), lock.get("meta")]:
            if item:
                paths.add(Path(item["path"]))
        for key in ["calibration_training_scores", "calibration_lineage"]:
            item = lock.get(key)
            if item:
                paths.add(Path(item["path"]))
    snapshot = e.ROOT.parent / "BASELINE_PROTECTION.json"
    if snapshot.exists():
        old = json.loads(snapshot.read_text())
        assert all(e.sha(p) == h for p, h in old["files"].items())
        return old
    values = {str(p): e.sha(p) for p in sorted(paths)}
    receipt = {
        "scope": "Existing V16 package, existing V17 inputs, corrected source tables, original scientific code and locked model/threshold objects",
        "files": values, "count": len(values),
        "bytes": sum(p.stat().st_size for p in paths),
        "created_Asia_Shanghai": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        "before_any_new_fit": True
    }
    e.atomic(snapshot, receipt)
    return receipt

def run_preprocess(item):
    result = e.preprocess_task(item)
    return {"kind": "subset_preprocess", **result}

def run_candidate(task):
    result = e.score_candidate(task)
    return {
        "kind": "candidate", "task": task, "seconds": result["seconds"],
        "peak_rss_bytes": result["peak_rss_bytes"], "candidate_id": result["candidate_id"],
        "eligible": result["eligible"], "prediction_file": result["prediction_file"],
        "prediction_sha256": result["prediction_sha256"]
    }

def main():
    output = e.OUT / "engineering"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "pilot.lock").open("w") as lock:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        baseline = protect_baseline()
        assert e.sha(e.SOURCE / "outputs/v4_development_inputs_20261018/SOURCE_LOCK.json") == e.contract()["source_lock_sha256"]
        assert e.sha(e.ROOT / "inputs/HYPERPARAMETER_POOLS.json") == e.contract()["main_route"]["pool_sha256"]
        import sklearn
        assert sklearn.__version__ == "1.5.2"
        for desc in e.descriptors():
            task = e.task_for(desc)
            assert str(e.legacy.cache_dir(task)) == desc["full_cache"]
            assert e.sha(Path(desc["full_cache"]) / "COMPLETE.json") == desc["full_cache_receipt_sha256"]
            assert e.qualified(Path(desc["full_cache"]), e.legacy.cache_signature(task))
        subprocess.run([sys.executable, "-B", str(e.ROOT / "work/qualify_backend.py")], check=True)
        notes = []
        for method in ["cart", "bayes", "random_forest"]:
            desc = next(d for d in e.descriptors() if d["method"] == method)
            for count in [1, 26]:
                with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
                    notes.append(pool.submit(run_preprocess, (desc, count)).result())
                e.atomic(output / "PILOT_PROGRESS.json", {"phase": "subset_qualification", "accepted": len(notes), "latest": notes[-1]})
        tasks = e.candidate_tasks("rfe")
        for family in e.contract()["main_route"]["families"]:
            task = next(t for t in tasks if t["line"] == "geography" and t["context"] == "outer_0" and t["family"] == family and t["count"] == 3 and t["pool_index"] == 1)
            with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
                notes.append(pool.submit(run_candidate, task).result())
            e.atomic(output / "PILOT_PROGRESS.json", {"phase": "family_qualification", "accepted": len(notes), "latest": notes[-1]})
        sparse = next(t for t in e.candidate_tasks("sparse") if t["line"] == "geography" and t["context"] == "outer_0" and t["family"] == "LASSO" and t["params"]["C"] == .01)
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
            notes.append(pool.submit(run_candidate, sparse).result())
        differences = []
        import numpy as np
        for line, family in [("geography", "LR"), ("temporal", "SGBT")]:
            source = e.SOURCE / f"outputs/formal_development_20261018_v1/search_v2/{line}/preop/preop/selected/final/{family}/TRIALS.json"
            selected = json.loads(source.read_text())["selected"]
            task = next(t for t in tasks if t["line"] == line and t["context"] == "final" and t["family"] == family and t["count"] == selected["params"]["selector_k"] and t["pool_index"] == 0)
            with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
                notes.append(pool.submit(run_candidate, task).result())
            new = np.load(notes[-1]["prediction_file"], allow_pickle=False)
            old = np.load(selected["prediction_file"], allow_pickle=False)
            assert e.sha(selected["prediction_file"]) == selected["prediction_sha256"]
            assert np.array_equal(new["excel_row"], old["excel_row"])
            assert np.array_equal(new["group_hash"], old["group_hash"])
            assert np.array_equal(new["y"], old["y"])
            delta = float(np.max(np.abs(new["prob_raw"] - old["prob_raw"])))
            assert delta <= 1e-12, delta
            differences.append({"line": line, "family": family, "max_abs_probability_error": delta, "original_prediction_sha256": selected["prediction_sha256"]})
        receipt = {
            "status": "PASS_ENGINEERING_BEFORE_NEW_HELDOUT_EVALUATION",
            "protocol_sha256": e.protocol_hash(), "engine_sha256": e.code_hash(),
            "pilot_code_sha256": e.sha(__file__), "baseline_count": baseline["count"],
            "baseline_protection_sha256": e.sha(e.ROOT.parent / "BASELINE_PROTECTION.json"),
            "cases": notes, "original_factory_replay": differences,
            "max_pilot_peak_rss_bytes": max(n["peak_rss_bytes"] for n in notes),
            "scientific_acceptance": False,
            "new_heldout_metrics_computed": False
        }
        e.atomic(output / "ENGINEERING_ACCEPTANCE.json", receipt)
        print(json.dumps({k: v for k, v in receipt.items() if k != "cases"}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        e.atomic(e.OUT / "engineering/FAILURE.json", {"traceback": traceback.format_exc(), "time": time.time()})
        raise


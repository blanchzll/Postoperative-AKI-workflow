
"""Measured CPU/CUDA histogram qualification on development inputs only."""
from pathlib import Path
import sys
import time
import json
import warnings
import resource
import subprocess
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from threadpoolctl import threadpool_limits

PARAMS = {
    "n_estimators": 500, "max_depth": 4, "learning_rate": .03,
    "min_child_weight": 3, "subsample": .9, "colsample_bytree": .8
}

def measure(item):
    count, device, measured_round = item
    desc = e.descriptor("geography", "outer_0", 0)
    task, directory, ranking_sha = e.subset(desc, count)
    train, meta, valid, valid_meta, spec = e.load_frames(task, directory)
    encoder, fallback = e.models.encoder(spec, train, {})
    model = e.models.estimator("XGB", PARAMS, 1)
    model.set_params(device=device)
    pipe = Pipeline([("encode", encoder), ("constant", VarianceThreshold()), ("model", model)])
    before_gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free,memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    ).stdout.strip()
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        started = time.perf_counter()
        pipe.fit(train, meta.y)
        pred = pipe.predict_proba(valid)[:, 1]
        elapsed = time.perf_counter() - started
    assert np.isfinite(pred).all()
    actual = json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
    return {
        "count": count, "requested_device": device, "actual_device": actual,
        "round": measured_round, "seconds_fit_and_predict": elapsed,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "GPU_before_MiB_temperature": before_gpu,
        "warnings": sorted(set(str(w.message)[:800] for w in caught)),
        "pred": pred, "input_receipt_sha256": e.sha(directory / "COMPLETE.json"),
        "ranking_sha256": ranking_sha
    }

def main():
    contract_path = e.ROOT / "BACKEND_QUALIFICATION_CONTRACT.json"
    output = e.OUT / "engineering"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    differences = []
    for count in [3, 15, 27]:
        predictions = {}
        for measured_round in [0, 1, 2]:
            devices = ["cpu", "cuda"] if measured_round != 2 else ["cuda", "cpu"]
            for device in devices:
                with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
                    record = pool.submit(measure, (count, device, measured_round)).result()
                predictions[device] = record.pop("pred")
                records.append(record)
                e.atomic(output / "BACKEND_PROGRESS.json", {"complete_measurements": len(records), "latest": record})
        delta = np.abs(predictions["cpu"] - predictions["cuda"])
        differences.append({"count": count, "max_abs_probability_difference": float(delta.max()), "mean_abs_probability_difference": float(delta.mean())})
    cpu = [r["seconds_fit_and_predict"] for r in records if r["round"] > 0 and r["requested_device"] == "cpu"]
    gpu = [r["seconds_fit_and_predict"] for r in records if r["round"] > 0 and r["requested_device"] == "cuda"]
    compatible = all(r["actual_device"].startswith("cuda") for r in records if r["requested_device"] == "cuda")
    equivalent = max(d["max_abs_probability_difference"] for d in differences) <= 1e-6
    faster = float(np.median(gpu)) < float(np.median(cpu))
    selected = "cuda" if compatible and equivalent and faster else "cpu"
    result = {
        "status": "PASS_MEASURED_BACKEND_DECISION",
        "contract_sha256": e.sha(contract_path), "protocol_sha256": e.protocol_hash(),
        "code_sha256": e.sha(__file__), "engine_sha256": e.code_hash(),
        "params": PARAMS, "measurements": records, "numerical_differences": differences,
        "compatible_cuda": compatible, "qualified_probability_agreement": equivalent,
        "CUDA_faster_median_total_time": faster, "selected_backend": selected,
        "median_CPU_seconds": float(np.median(cpu)), "median_CUDA_seconds": float(np.median(gpu)),
        "gpu_concurrency": 1 if selected == "cuda" else 0,
        "new_heldout_metrics_used": False, "old_models_retrained": False
    }
    e.atomic(output / "BACKEND_ACCEPTANCE.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "measurements"}), flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        e.atomic(e.OUT / "engineering/BACKEND_FAILURE.json", {"error": traceback.format_exc()})
        raise


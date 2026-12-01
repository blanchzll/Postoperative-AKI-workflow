"""Full-pipeline permutation Shapley estimates for the new primary models."""
from pathlib import Path
import sys
import os
import json
import hashlib
import time
import resource
import fcntl
import traceback
import importlib.util
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e
import locked_current_runtime as current
import numpy as np
import pandas as pd

ORIGINAL = e.SOURCE / "work/locked_pipeline_shap_20261024_v1"
sys.path.insert(0, str(ORIGINAL))
specification = importlib.util.spec_from_file_location("qualified_original_shap", ORIGINAL / "explain.py")
native = importlib.util.module_from_spec(specification)
specification.loader.exec_module(native)
from pair_summary import summarize_pairs

OUT = e.OUT / "shap_current_v1"
CONTRACT = e.ROOT / "SHAP_CURRENT_LOCK_V1.json"

def read(path):
    return json.loads(Path(path).read_text())

def execute(line):
    contract = read(CONTRACT)
    for path, digest in contract["code_sha256"].items():
        assert e.sha(path) == digest
    frame, meta, lock_path, lock, bundle, calibration, definition = current.development(line)
    route = line + "_preop_preop_compact"
    old_path = e.SOURCE / "outputs/locked_pipeline_shap_20261024_v1/routes" / route / "EXPLANATION_LOCK.json"
    assert e.sha(old_path) == contract["reference_locks"][line]
    previous = read(old_path)
    metadata = meta.set_index("excel_row", drop=False)
    data = frame.copy()
    data.index = meta.excel_row
    target_meta = metadata.loc[previous["reference_rows"]]
    background_meta = metadata.loc[previous["background_rows"]]
    assert target_meta.group_hash.nunique() == 128
    assert background_meta.group_hash.nunique() == 16
    target = data.loc[previous["reference_rows"], lock["input_columns"]]
    background = data.loc[previous["background_rows"], lock["input_columns"]]
    keys = e.legacy.keys(target_meta)
    directory = OUT / line
    directory.mkdir(parents=True, exist_ok=True)
    signature = {
        "contract_sha256": e.sha(CONTRACT), "model_lock_sha256": e.sha(lock_path),
        "reference_rows": previous["reference_rows"], "background_rows": previous["background_rows"],
        "features": lock["input_columns"],
    }
    if e.qualified(directory, signature):
        return str(directory)
    e.atomic(directory / "EXPLANATION_LOCK.json", signature)
    target_meta[["excel_row", "group_hash"]].to_csv(directory / "PRIVATE_REFERENCE_IDENTITY.csv", index=False)
    target.to_csv(directory / "PRIVATE_REFERENCE_INPUTS.csv", index_label="excel_row")

    def predict(values, case_keys):
        return current.predict(bundle, calibration, values, case_keys)

    expected = np.column_stack(predict(target, keys))
    solo = np.array([np.column_stack(predict(target.iloc[index:index + 1], keys[index:index + 1]))[0]
                     for index in range(4)])
    np.testing.assert_allclose(solo, expected[:4], rtol=0, atol=1e-12)
    pairs = np.empty((16, 2, len(target), len(target.columns), 2))
    baselines = np.empty((16, 2, len(target), 2))
    started = time.time()
    for background_index in range(16):
        for permutation_index in range(2):
            path = directory / f"background_{background_index:02d}_draw_{permutation_index:02d}.npz"
            receipt_path = path.with_suffix(".COMPLETE.json")
            text = f"20261024|{route}|{background_index}|{permutation_index}"
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
            order = np.random.default_rng(seed).permutation(len(target.columns))
            if receipt_path.exists():
                receipt = read(receipt_path)
                assert receipt["signature"] == signature
                assert receipt["permutation"] == order.tolist() and e.sha(path) == receipt["sha256"]
                payload = np.load(path, allow_pickle=False)
                values, baseline, endpoint = payload["values"], payload["baseline"], payload["endpoint"]
            else:
                values, baseline, endpoint = native.evaluate_pair(
                    predict, target, background.iloc[background_index:background_index + 1],
                    keys, order,
                )
                np.testing.assert_allclose(endpoint, expected, rtol=1e-10, atol=1e-10)
                np.savez_compressed(path, values=values, baseline=baseline, endpoint=endpoint)
                e.atomic(receipt_path, {"signature": signature, "permutation": order.tolist(),
                                        "sha256": e.sha(path)})
            pairs[background_index, permutation_index] = values
            baselines[background_index, permutation_index] = baseline
            e.atomic(directory / "PROGRESS.json", {"completed_pairs": background_index * 2 + permutation_index + 1,
                                                  "total_pairs": 32, "paths_per_pair": 2})
    summary = summarize_pairs(pairs)
    means, mcse = summary["mean"], summary["mc_se"]
    baseline = baselines.mean(axis=(0, 1))
    error = float(np.max(np.abs(means.sum(axis=1) + baseline - expected)))
    assert error <= 1e-10
    np.savez_compressed(directory / "PRIVATE_SHAP_VALUES.npz", values=means, mc_se=mcse,
                        baseline=baseline, prediction=expected, features=np.asarray(target.columns),
                        excel_row=target_meta.excel_row.to_numpy())
    importance = []
    for feature_index, feature in enumerate(target.columns):
        for channel, scale in enumerate(["raw_probability", "calibrated_probability"]):
            importance.append({
                "line": line, "feature": feature, "scale": scale,
                "mean_absolute_SHAP": float(np.mean(np.abs(means[:, feature_index, channel]))),
                "mean_signed_SHAP": float(np.mean(means[:, feature_index, channel])),
                "mean_MC_SE": float(np.mean(mcse[:, feature_index, channel])),
                "reference_records": len(target), "reference_groups": 128,
                "background_groups": 16, "independent_permutations_per_background": 2,
            })
    pd.DataFrame(importance).to_csv(directory / "FEATURE_IMPORTANCE.csv", index=False)
    e.atomic(directory / "DIAGNOSTICS.json", {
        "additivity_max_abs": error, "batch_single_probe_max_abs": float(np.max(np.abs(solo - expected[:4]))),
        "complete_pipeline": "Source-trained imputer, encoder, classifier and calibration",
        "case_key_fixed_through_hybrids": True, "reference_is_development_only": True,
        "reference_IDs_reused_from_original_method": True,
        "MC_SE": "Within-background independent antithetic-pair error only",
        "causal_effect": False, "correlated_hybrid_inputs": True,
        "new_models_fitted": 0, "seconds": time.time() - started,
        "peak_RSS_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    })
    files = [p for p in directory.iterdir() if p.is_file() and p.name != "COMPLETE.json"]
    e.atomic(directory / "COMPLETE.json", {
        "signature": signature, "status": "PASS_CURRENT_PRIMARY_FULL_PIPELINE_SHAP",
        "pairs": 32, "paths": 64, "reference_groups": 128,
        "files": {p.name:e.sha(p) for p in files},
    })
    return str(directory)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "RUN.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
            done = [future.result() for future in as_completed(
                [pool.submit(execute, line) for line in ["geography", "temporal"]])]
        table = pd.concat([pd.read_csv(Path(path) / "FEATURE_IMPORTANCE.csv") for path in done])
        table.to_csv(OUT / "FEATURE_IMPORTANCE.csv", index=False)
        e.atomic(OUT / "NUMERICAL_ACCEPTANCE.json", {
            "status": "PASS_TWO_NEW_PRIMARY_SHAP_ROUTES_REVIEW_REQUIRED",
            "contract_sha256": e.sha(CONTRACT),
            "route_receipts": {path:e.sha(Path(path)/"COMPLETE.json") for path in done},
            "new_predictive_fits": 0, "old10route_results_unchanged": True,
        })

if __name__ == "__main__":
    try:
        main()
    except Exception:
        e.atomic(OUT / "FAILURE.json", {"traceback":traceback.format_exc(), "time":time.time()})
        raise


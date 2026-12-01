"""Independent weighted rank/count reconstruction without production metric kernels."""
from pathlib import Path
import sys
import os
import json
import traceback
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import root

OUT = e.OUT / "independent_metrics_current_v1"

def read(path):
    return json.loads(Path(path).read_text())

def reconstruct(y, probability, groups, records, weight, rank_only=False):
    y = np.asarray(y, dtype=float)
    p = np.asarray(probability, dtype=float)
    w = np.asarray(weight, dtype=float)
    n = float(w.sum())
    events = float(w @ y)
    nonevents = n - events
    order = np.argsort(-p, kind="stable")
    stops = np.r_[np.flatnonzero(np.diff(p[order]) != 0) + 1, len(p)]
    starts = np.r_[0, stops[:-1]]
    total = np.add.reduceat(w[order], starts)
    positive = np.add.reduceat((w * y)[order], starts)
    negative = total - positive
    cumulative_positive = np.cumsum(positive)
    cumulative_total = np.cumsum(total)
    # Descending-score Mann-Whitney statistic, including half-credit ties.
    negative_below = nonevents - np.cumsum(negative)
    auc = float(positive @ (negative_below + .5 * negative) / (events * nonevents)) if events * nonevents else np.nan
    precision = np.divide(cumulative_positive, cumulative_total, out=np.zeros_like(total), where=cumulative_total > 0)
    ap = float(precision @ positive / events) if events else np.nan
    result = {"n": n, "events": events, "event_rate": events / n, "AUROC": auc, "AP": ap}
    if not rank_only:
        result.update(Brier=float(w @ ((y - p)**2) / n),
                      observed_expected=float(events / (w @ p)) if w @ p else np.nan)
        for threshold in [.01, .02, .03, .05, .075, .1, .15, .2]:
            mask = p >= threshold
            result[f"net_benefit_{threshold}"] = float(
                (w @ (y * mask) - (w @ ((1 - y) * mask)) * threshold / (1 - threshold)) / n)
    ranked = np.array(sorted(range(len(y)), key=lambda i: (-p[i], str(groups[i]), str(records[i]))))
    multiplicity = w[ranked]
    before = np.cumsum(multiplicity) - multiplicity
    for percent in [10, 20]:
        capacity = int(np.ceil(percent * n / 100))
        reviewed = np.minimum(np.maximum(capacity - before, 0), multiplicity)
        captured = float(reviewed @ y[ranked])
        false = capacity - captured
        prefix = f"capacity{percent}_"
        values = {"reviewed_n": capacity, "captured_n": captured,
                  "missed_n": events - captured, "false_alerts_n": false,
                  "sensitivity": captured / events if events else np.nan,
                  "PPV": captured / capacity if capacity else np.nan,
                  "specificity": 1 - false / nonevents if nonevents else np.nan,
                  "captured_per1000": 1000 * captured / n,
                  "missed_per1000": 1000 * (events - captured) / n,
                  "reviewed_per1000": 1000 * capacity / n,
                  "false_alerts_per1000": 1000 * false / n}
        result.update({prefix + key: value for key, value in values.items()})
    return result

def check_task(task):
    output_root, context, model = task
    directory = OUT / context["context"] / model["name"]
    directory.mkdir(parents=True, exist_ok=True)
    complete = directory / "COMPLETE.json"
    sample_path = Path(output_root) / "metric_samples" / context["context"] / (model["name"] + ".npz")
    if complete.exists():
        receipt = read(complete)
        assert receipt["code_sha256"] == e.sha(__file__)
        assert receipt["input_data_sha256"] == e.sha(context["data"])
        assert receipt["metric_samples_sha256"] == e.sha(sample_path)
        return receipt
    data = pd.read_csv(context["data"], dtype={"group_hash": str, "excel_row": str},
                       float_precision="round_trip")
    weights = np.load(context["weights"])["weights"]
    with np.load(Path(output_root) / "metric_samples" / context["context"] / (model["name"] + ".npz")) as payload:
        fields = payload["fields"].tolist()
        samples = payload["samples"].copy()
    point = pd.read_csv(Path(output_root) / "POINT_ESTIMATES.csv", float_precision="round_trip")
    point = point.loc[point.context.eq(context["context"]) & point.model.eq(model["name"])].iloc[0]
    expected_point = reconstruct(data.y, data[model["name"]], data.group_hash, data.excel_row,
                                 np.ones(len(data)), model.get("rank_only", False))
    for field, value in expected_point.items():
        np.testing.assert_allclose(value, point[field], rtol=0, atol=1e-10, equal_nan=True,
                                   err_msg=f"Point {context['context']} {model['name']} {field}")
    maximum = 0.
    comparisons = 0
    for rep, weight in enumerate(weights):
        current = reconstruct(data.y, data[model["name"]], data.group_hash, data.excel_row,
                              weight, model.get("rank_only", False))
        for field, value in current.items():
            if field not in fields:
                continue
            observed = samples[rep, fields.index(field)]
            np.testing.assert_allclose(value, observed, rtol=0, atol=1e-10, equal_nan=True,
                                       err_msg=f"Replicate{rep} {field}")
            if np.isfinite(value):
                maximum = max(maximum, abs(value - observed))
            comparisons += 1
    # Independently solve point calibration score equations. No prediction update.
    calibration = {}
    if not model.get("rank_only", False):
        p = np.clip(data[model["name"]].to_numpy(), 1e-6, 1 - 1e-6)
        x = logit(p)
        y = data.y.to_numpy()
        offset = root(lambda b: np.array([(y - expit(x + b[0])).sum()]), [0.])
        fit = root(lambda b: np.array([(y - expit(b[0] + b[1] * x)).sum(),
                                      x @ (y - expit(b[0] + b[1] * x))]), [0., 1.])
        if offset.success and fit.success:
            calibration = {"independent_offset": float(offset.x[0]),
                           "independent_joint_intercept": float(fit.x[0]),
                           "independent_slope": float(fit.x[1])}
            for key, value in [("calibration_intercept", offset.x[0]),
                               ("calibration_joint_intercept", fit.x[0]),
                               ("calibration_slope", fit.x[1])]:
                np.testing.assert_allclose(value, point[key], rtol=0, atol=1e-5)
        else:
            calibration = {"score_equation_solution_converged": False,
                           "reason": "Retained unsolved diagnostic; primary rank/count verification unaffected"}
    receipt = {"context": context["context"], "model": model["name"], "code_sha256": e.sha(__file__),
               "metric_scalar_checks": comparisons, "replicates": len(weights),
               "maximum_absolute_error": maximum, "point_calibration": calibration,
               "production_metric_functions_called": False,
               "input_data_sha256": e.sha(context["data"]),
               "metric_samples_sha256": e.sha(Path(output_root) / "metric_samples" / context["context"] / (model["name"] + ".npz"))}
    e.atomic(directory / "COMPLETE.json", receipt)
    return receipt

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for name in ["evaluation_augmented_v2", "public_current_v1"]:
        output_root = e.OUT / name
        contexts = read(output_root / "CONTEXTS.json")
        for context in contexts:
            for model in context["models"]:
                tasks.append((str(output_root), context, model))
    receipts = []
    with ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context("fork")) as pool:
        for future in as_completed([pool.submit(check_task, task) for task in tasks]):
            receipts.append(future.result())
            e.atomic(OUT / "STATUS.json", {"accepted": len(receipts), "total": len(tasks)})
    e.atomic(OUT / "NUMERICAL_ACCEPTANCE.json", {
        "status": "PASS_INDEPENDENT_ALL_STORED_RANK_COUNT_BRIER_DCA_SAMPLES",
        "model_contexts": len(receipts), "checks": sum(x["metric_scalar_checks"] for x in receipts),
        "maximum_absolute_error": max(x["maximum_absolute_error"] for x in receipts),
        "new_predictive_fits": 0, "production_statistical_kernels_reused": False,
        "receipts": receipts, "code_sha256": e.sha(__file__)})

if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        e.atomic(OUT / "FAILURE.json", {"traceback": traceback.format_exc()})
        raise

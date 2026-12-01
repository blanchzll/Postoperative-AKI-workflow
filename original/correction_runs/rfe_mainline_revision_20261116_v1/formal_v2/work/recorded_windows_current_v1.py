"""New fixed primary scores at the existing public recorded-SCr landmark."""
from pathlib import Path
import sys
import os
import json
import hashlib
import fcntl
import traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e
import numpy as np
import pandas as pd
sys.path.insert(0, str(e.SOURCE / "work/benchmark_and_leadtime_20261024_v1"))
import leadtime as native

OUT = e.OUT / "recorded_windows_current_v1"
CONTRACT = e.ROOT / "RECORDED_WINDOWS_CURRENT_LOCK_V1.json"
SHARED = None

def read(path):
    return json.loads(Path(path).read_text())

def block(start):
    data, lag, weights, models, signature = SHARED
    directory = OUT / "blocks" / f"{start:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    complete = directory / "COMPLETE.json"
    if complete.exists():
        receipt = read(complete)
        assert receipt["signature"] == signature
        assert e.sha(directory / "SAMPLES.csv") == receipt["sha256"]
        return receipt
    rows = []
    groups = data.group_hash.astype(str).tolist()
    records = data.excel_row.astype(str).tolist()
    for rep in range(start, min(start + 50, 2000)):
        idx, gs, rs = native.stats.expanded(weights[rep], groups, records)
        for model in models:
            name = model["name"]
            prob = data[name].to_numpy()[idx]
            y = data.y.to_numpy()[idx]
            timing = lag[idx]
            masks = {"source_sensitivity80": prob >= model["thresholds"]["training_sensitivity80"]}
            risk = native.stats.FixedRisk(y, prob, gs, rs)
            for cap in [.1, .2]:
                masks[f"retrospective_capacity{int(cap * 100)}"] = risk.review_counts(cap).astype(bool)
            for rule, mask in masks.items():
                rows.append(dict(replicate=rep, model=name, rule=rule,
                                 **native.metrics(y, timing, mask)))
    pd.DataFrame(rows).to_csv(directory / "SAMPLES.csv", index=False)
    receipt = {"signature": signature, "sha256": e.sha(directory / "SAMPLES.csv"),
               "replicates": min(50, 2000 - start)}
    e.atomic(complete, receipt)
    return receipt

def main():
    global SHARED
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "RUN.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract = read(CONTRACT)
        for key in ["code_sha256", "input_sha256"]:
            for path, digest in contract[key].items():
                assert e.sha(path) == digest
        context = read(e.OUT / "public_current_v1/contexts/INSPIRE_current/INPUTS.json")
        data = pd.read_csv(context["data"], dtype={"excel_row": str, "group_hash": str},
                           float_precision="round_trip")
        clocks = pd.read_csv(e.SOURCE / "outputs/benchmark_and_leadtime_20261024_v1/PRIVATE_LEADTIME_JOIN.csv",
                             dtype={"record_key": str}, float_precision="round_trip").set_index("record_key")
        clocks = clocks.loc[data.excel_row]
        np.testing.assert_array_equal(clocks.y_scr, data.y)
        assert len(data) == 6043 and int(data.y.sum()) == 253
        assert data.group_hash.is_unique and clocks.subject_id.is_unique
        event = data.y.to_numpy() == 1
        assert clocks.loc[event, "first_observed_criterion_time"].notna().all()
        assert (clocks.loc[event, "first_observed_criterion_time"] > clocks.loc[event, "opend_time"]).all()
        lag = (clocks.first_observed_criterion_time - clocks.opstart_time).to_numpy() / 60
        weights = np.load(context["weights"])["weights"]
        assert hashlib.sha256(weights.astype("<i8").tobytes()).hexdigest() == context["resample_weight_sha256"]
        models = [item for item in context["models"] if not item["name"].endswith("__raw")]
        points = []
        for model in models:
            name = model["name"]
            p = data[name].to_numpy()
            y = data.y.to_numpy()
            risk = native.stats.FixedRisk(y, p, data.group_hash.tolist(), data.excel_row.tolist())
            masks = {"source_sensitivity80": p >= model["thresholds"]["training_sensitivity80"]}
            for cap in [.1, .2]:
                masks[f"retrospective_capacity{int(cap * 100)}"] = risk.review_counts(cap).astype(bool)
            for rule, mask in masks.items():
                points.append(dict(model=name, rule=rule, **native.metrics(y, lag, mask)))
        point_frame = pd.DataFrame(points)
        point_frame.to_csv(OUT / "POINT.csv", index=False)
        signature = {"contract_sha256": e.sha(CONTRACT), "public_data_sha256": context["data_sha256"]}
        SHARED = data, lag, weights, models, signature
        pilot = block(0)
        with ProcessPoolExecutor(max_workers=16, mp_context=mp.get_context("fork")) as pool:
            tasks = {pool.submit(block, start): start for start in range(50, 2000, 50)}
            for count, future in enumerate(as_completed(tasks), start=2):
                future.result()
                e.atomic(OUT / "STATUS.json", {"state": "RUNNING", "blocks": count, "total": 40})
        samples = pd.concat([pd.read_csv(OUT / "blocks" / f"{start:04d}" / "SAMPLES.csv",
                                        float_precision="round_trip")
                             for start in range(0, 2000, 50)], ignore_index=True)
        samples.to_csv(OUT / "SAMPLES.csv", index=False)
        intervals = []
        for (model, rule), part in samples.groupby(["model", "rule"], sort=True):
            point = point_frame.loc[point_frame.model.eq(model) & point_frame.rule.eq(rule)].iloc[0]
            for metric in samples.columns.difference(["replicate", "model", "rule"]):
                values = part[metric].dropna().to_numpy()
                low, high = np.quantile(values, [.025, .975]) if len(values) else [np.nan, np.nan]
                intervals.append(dict(model=model, rule=rule, metric=metric, estimate=point[metric],
                                      lower95=low, upper95=high, valid_replicates=len(values)))
        pd.DataFrame(intervals).to_csv(OUT / "INTERVALS.csv", index=False)
        e.atomic(OUT / "NUMERICAL_ACCEPTANCE.json", {
            "status": "PASS_TWO_CURRENT_PRIMARY_SIX_RECORDED_WINDOW_RULES_REVIEW_REQUIRED",
            "contract_sha256": e.sha(CONTRACT), "n": len(data), "events": int(data.y.sum()),
            "replicates": 2000, "seed": 20261017,
            "resample_weight_sha256": context["resample_weight_sha256"],
            "all253_events_in_denominator": True, "new_predictive_fits": 0,
            "scope": "Fixed surgery-start to first recorded postoperative SCr criterion. No actual alert/result-release/biological onset time claim.",
            "files": {name: e.sha(OUT / name) for name in ["POINT.csv", "SAMPLES.csv", "INTERVALS.csv"]}})
        e.atomic(OUT / "STATUS.json", {"state": "NUMERICAL_COMPLETE", "owned_workers": 0})

if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        e.atomic(OUT / "FAILURE.json", {"traceback": traceback.format_exc()})
        raise

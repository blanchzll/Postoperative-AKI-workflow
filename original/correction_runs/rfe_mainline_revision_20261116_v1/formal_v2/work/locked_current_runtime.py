"""Read-only access to the two newly locked primary pipelines."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e
import finalize_models as final

def load(line):
    path = e.OUT / "post_development/locked_models" / line / "RF_RFE/oneSE/MODEL_LOCK.json"
    lock = json.loads(path.read_text())
    bundle_reference = lock["raw_bundle"]
    calibration_reference = lock["calibrator"]
    assert e.sha(bundle_reference["path"]) == bundle_reference["sha256"]
    assert e.sha(calibration_reference["path"]) == calibration_reference["sha256"]
    bundle = joblib.load(bundle_reference["path"])
    calibration = joblib.load(calibration_reference["path"])
    assert bundle["input_columns"] == lock["input_columns"]
    receipt = json.loads((Path(bundle_reference["path"]).parent / "COMPLETE.json").read_text())
    definition = {
        "method": receipt["imputation_method"], "params": bundle["params"],
        "columns": bundle["input_columns"], "spec": bundle["spec"],
    }
    return path, lock, bundle, calibration, definition

def development(line):
    path, lock, bundle, calibration, definition = load(line)
    rows, _, method = final.context_rows(line, "final")
    meta = final.metadata().loc[rows].copy()
    assert meta[line + "_partition_v2"].eq("development").all()
    assert e.digest(rows) == lock["training_rows_sha256"]
    assert len(meta) == lock["training_n"] and int(meta.y.sum()) == lock["training_events"]
    order = sorted(range(len(meta)), key=lambda i: (str(meta.iloc[i].group_hash),
                                                   str(meta.iloc[i].excel_row)))
    meta = meta.iloc[order].reset_index(drop=True)
    frame = final.raw_frame(meta.excel_row.tolist(), definition["spec"]).reset_index(drop=True)
    return frame, meta, path, lock, bundle, calibration, definition

def predict(bundle, calibration, frame, case_keys):
    raw = final.predict_raw(bundle, frame, case_keys)
    calibrated = final.apply_calibration(calibration, raw)
    return np.asarray(raw, dtype=float), np.asarray(calibrated, dtype=float)


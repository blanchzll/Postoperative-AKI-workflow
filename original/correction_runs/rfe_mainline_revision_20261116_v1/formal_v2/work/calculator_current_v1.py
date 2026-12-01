"""Isolated current-primary calculator preparation and inference concordance."""
from pathlib import Path
import os
import sys
import json
import shutil
import hashlib
import traceback
import importlib.util

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e
import finalize_models as final
import locked_current_runtime as current
import numpy as np
import pandas as pd

OUT = e.OUT / "calculator_current_v1"
APP = OUT / "app"
ORIGINAL = e.SOURCE / "outputs/calculator_release_20261025_v1/app"

ENGINE = '''"""Frozen current-primary inference for CLI and local web."""
from pathlib import Path
import sys
import os
import json
import hashlib
import threading
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from input_validation import validate_records

APP = Path(__file__).resolve().parent
VERSION = json.loads((APP / "VERSION.json").read_text())
sys.path.insert(0, str(APP / "runtime"))
import stable_imputer

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def parse_json(text):
    def pairs(items):
        data = {}
        for key, value in items:
            if key in data:
                raise ValueError("Duplicate JSON field")
            data[key] = value
        return data
    def invalid(value):
        raise ValueError("Non-finite JSON number")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)

class Calculator:
    def __init__(self, root=None):
        self.root = Path(root or VERSION["formal_root"])
        self.catalog = json.loads((APP / "catalog.json").read_text())
        self.cache = {}
        self.lock = threading.RLock()

    def public_catalog(self):
        return {"version": VERSION["calculator_version"], "routes": {
            name: {key: item[key] for key in ["label", "identity", "fields", "thresholds"]}
            for name, item in self.catalog.items()}}

    def validate(self, payload):
        if not isinstance(payload, dict) or set(payload) != {"route", "records", "units"}:
            raise ValueError("Expected route, records and units")
        route = payload["route"]
        if not isinstance(route, str) or route not in self.catalog:
            raise ValueError("Unknown model route")
        item = self.catalog[route]
        return route, validate_records(payload["records"], item["fields"], payload["units"])

    def _load(self, route):
        if route in self.cache:
            return self.cache[route]
        item = self.catalog[route]
        path = self.root / item["manifest"]
        if sha(path) != item["manifest_sha256"]:
            raise ValueError("Model manifest checksum mismatch")
        manifest = json.loads(path.read_text())
        values = []
        for key in ["raw_bundle", "calibrator"]:
            reference = manifest[key]
            relative = Path(reference["path"]).parts
            relative = Path(*relative[relative.index("outputs"):])
            state = self.root / relative
            if sha(state) != reference["sha256"]:
                raise ValueError("Model state checksum mismatch")
            values.append(joblib.load(state))
        self.cache[route] = tuple(values)
        return self.cache[route]

    def probabilities(self, route, records):
        bundle, calibration = self._load(route)
        keys = [row["case_key"] for row in records]
        frame = pd.DataFrame([{name: row[name] for name in bundle["input_columns"]}
                              for row in records])
        frame = frame.apply(pd.to_numeric, errors="raise")
        filled = bundle["imputer"].transform(frame, keys)
        raw = bundle["pipeline"].predict_proba(filled)[:, 1]
        p = np.clip(raw, 1e-6, 1 - 1e-6)
        probability = calibration.predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]
        if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
            raise ValueError("Invalid frozen prediction")
        return raw, probability

    def predict(self, payload):
        route, records = self.validate(payload)
        with self.lock, threadpool_limits(limits=1):
            raw, calibrated = self.probabilities(route, records)
        thresholds = self.catalog[route]["thresholds"]
        rows = []
        for index, record in enumerate(records):
            rows.append({"case_key": record["case_key"], "risk": float(calibrated[index]),
                         "raw_risk": float(raw[index]), "alerts": {
                             name: bool(calibrated[index] >= thresholds[name]) for name in
                             ["training_sensitivity80", "training_capacity10", "training_capacity20"]},
                         "missing_fields": [field["name"] for field in self.catalog[route]["fields"]
                                            if record[field["name"]] is None]})
        return {"version": VERSION["calculator_version"], "route": route,
                "thresholds": thresholds, "predictions": rows}
'''

def prepare():
    APP.mkdir(parents=True, exist_ok=True)
    runtime = APP / "runtime"
    runtime.mkdir(exist_ok=True)
    for name in ["input_validation.py", "cli.py", "web.py"]:
        shutil.copyfile(ORIGINAL / name, APP / name)
    for source in [e.SOURCE / "work/v2_stable_imputation_20261017/stable_imputer.py",
                   e.SOURCE / "work/python_six_outcomes_20261017/mixed_imputer.py",
                   e.SOURCE / "work/python_six_outcomes_20261017/donor_helpers.py"]:
        shutil.copyfile(source, runtime / source.name)
    html = (ORIGINAL / "index.html").read_text()
    html = html.replace("术前评估与术毕风险更新", "术前精简模型")
    (APP / "index.html").write_text(html)
    (APP / "engine.py").write_text(ENGINE)
    original = json.loads((ORIGINAL / "catalog.json").read_text())
    fields = {field["name"]: field for route in original.values() for field in route["fields"]}
    catalog = {}
    for line, name in [("geography", "地理验证开发模型 · 7项"), ("temporal", "时间验证开发模型 · 2项")]:
        path, lock, bundle, calibration, definition = current.load(line)
        route = line + "_preop_preop_compact"
        catalog[route] = {"label": name, "manifest": str(path.relative_to(e.ROOT)),
                          "manifest_sha256": e.sha(path), "identity": lock["identity"],
                          "family": lock["family"], "fields": [fields[c] for c in lock["input_columns"]],
                          "thresholds": lock["training_thresholds"]}
    e.atomic(APP / "catalog.json", catalog)
    e.atomic(APP / "VERSION.json", {"calculator_version": "current7_2_oneSE_20261117_v1",
                                     "formal_root": str(e.ROOT), "no_service_entry_switch": True})
    browser = (e.SOURCE / "work/calculator_current_20261029_v1/browser_qa.js").read_text()
    browser = browser.replace("length===9", "length===7").replace("nine labelled", "seven labelled")
    browser = browser.replace("temporal_paired_endop_full", "temporal_preop_preop_compact")
    browser = browser.replace("length===38", "length===2").replace("38-input", "2-input")
    (OUT / "browser_qa.js").write_text(browser)
    e.atomic(OUT / "CODE_AND_SOURCE_LOCK.json", {
        "files": {str(p.relative_to(OUT)): e.sha(p) for p in OUT.rglob("*") if p.is_file()},
        "source_runtime_copied_unchanged": True, "new_predictive_fits": 0})

def qualify():
    spec = importlib.util.spec_from_file_location("current_calculator_engine", APP / "engine.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(APP))
    spec.loader.exec_module(module)
    calculator = module.Calculator(str(e.ROOT))
    results = []
    for line in ["geography", "temporal"]:
        directory = e.OUT / "evaluation/contexts" / (line + "_preop")
        data = pd.read_csv(directory / "PRIVATE_DATA.csv", dtype={"group_hash": str}, float_precision="round_trip")
        _, _, _, _, definition = current.load(line)
        raw_frame = final.raw_frame(data.excel_row.tolist(), definition["spec"])
        route = line + "_preop_preop_compact"
        item = calculator.catalog[route]
        columns = [field["name"] for field in item["fields"]]
        keys = e.legacy.keys(data)
        records = []
        for index, row in raw_frame.loc[:, columns].reset_index(drop=True).iterrows():
            records.append(dict(case_key=keys[index], **{name: None if pd.isna(row[name]) else float(row[name])
                                                         for name in columns}))
        units = {field["name"]: field["unit"] for field in item["fields"] if field.get("unit")}
        actual = []
        for start in range(0, len(records), 100):
            result = calculator.predict({"route": route, "records": records[start:start + 100], "units": units})
            actual.extend(row["risk"] for row in result["predictions"])
        target = data.new_RF_RFE_oneSE.to_numpy()
        np.testing.assert_allclose(actual, target, rtol=0, atol=1e-12)
        first = module.Calculator(str(e.ROOT)).predict({"route": route, "records": records[:1], "units": units})
        np.testing.assert_allclose(first["predictions"][0]["risk"], actual[0], rtol=0, atol=1e-12)
        results.append({"line": line, "records": len(records), "input_count": len(columns),
                        "maximum_error": float(np.max(np.abs(np.asarray(actual) - target)))})
    e.atomic(OUT / "INFERENCE_ACCEPTANCE.json", {"status": "PASS_CURRENT_TWO_ROUTE_HELDOUT_AND_RELOAD_CONCORDANCE",
                                                 "tolerance": 1e-12, "relative_tolerance": 0,
                                                 "routes": results, "new_fits": 0})

if __name__ == "__main__":
    try:
        prepare()
        qualify()
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        e.atomic(OUT / "FAILURE.json", {"traceback": traceback.format_exc()})
        raise

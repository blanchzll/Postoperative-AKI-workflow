
"""Pure input/dependency checks for post-development code, without new fitting."""
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e
import finalize_models as f

def main():
    checks = []
    for line in ["geography", "temporal"]:
        for context in ["final"] + ["outer_"+str(i) for i in range(5)]:
            rows, valid_rows, method = f.context_rows(line, context)
            checks.append({"line":line,"context":context,"train_n":len(rows),"valid_n":len(valid_rows),"method":method})
        receipt_path = e.SOURCE / f"outputs/model_lock_20261022_v1/base_fits/{line}/preop/preop/full/LR/COMPLETE.json"
        receipt = json.loads(receipt_path.read_text())
        source_directory = Path(receipt["cache_receipt"]).parent
        assert e.sha(source_directory / "COMPLETE.json") == receipt["cache_receipt_sha256"]
        rows, valid_rows, method = f.context_rows(line, "final")
        spec = e.legacy.spec_for("preop")
        legacy_signature = {
            "input":e.sha(e.legacy.INPUT/"preop_preop_features.csv"),
            "rows":rows,"spec":spec,"method":method,"seed":42,"iterations":5,"trees":200,"neighbors":5,
            "runtime_code":e.sha(e.SOURCE/"work/model_lock_20261022_v1/runtime.py"),
            "imputer_sources": {
                name:e.sha(e.SOURCE/"work"/name) for name in [
                    "v2_stable_imputation_20261017/stable_imputer.py",
                    "python_six_outcomes_20261017/mixed_imputer.py",
                    "python_six_outcomes_20261017/donor_helpers.py"
                ]
            }
        }
        expected = e.SOURCE/"outputs/model_lock_20261022_v1/cache"/e.digest(legacy_signature)[:24]
        assert expected == source_directory, (expected, source_directory)
        assert e.qualified(source_directory, legacy_signature)
        directory, frame = f.checked_train_cache(source_directory, rows, spec)
        import joblib
        imputer = joblib.load(directory/"imputer.joblib")
        assert set(imputer.cols) == set(spec["num"]+spec["cat"])
    output = e.OUT/"post_development_preflight"
    output.mkdir(exist_ok=True)
    e.atomic(output/"SOURCE_QUALIFICATION.json",{
        "status":"PASS_SOURCE_SCHEMAS_AND_LEGACY_FINAL_CACHE_BINDINGS_NO_NEW_FIT",
        "contexts":checks,"protocol_sha256":e.protocol_hash(),"engine_sha256":e.code_hash(),
        "post_code_sha256":e.sha(f.__file__),"new_fits":0,"new_target_scores":0
    })
    print("POST_SOURCE_QUALIFICATION_PASS_NO_NEW_FIT",flush=True)

if __name__=="__main__":
    main()


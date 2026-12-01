"""Finite stdlib preflight of package-local native POD1 runtime; never predicts."""
from pathlib import Path
import ast
import csv
import datetime
import hashlib
import importlib.util
import json
import os
import resource
import shutil
import signal
import sys
import tempfile
import time
import traceback

R = Path("/workspace/aki-prediction-manuscript/correction_runs/full_data_20261025_postslot")
O = R / "outputs"
B = O / "study_package_scope_20261030_v1"
W = R / "work/study_package_scope_20261030_v1"
DEST = B / "portable_pod1_runtime_preparation_r1"
OLD = B / "portable_pod1_runtime_preparation_v1"
ADAPTER_SHA = "cd1df4514d258aae95dfd5185a3681ea79ee0773d61a2f21cc08547c24f380ec"
OLD_MAP_SHA = "a54e7b5c03a840b5255a5c681fe5d257eedf26a6837716ebbf663ade343cc02a"
SOURCE_INVENTORY_SHA = "1acf18c0c34761eb4e9b29c2b68abf1366bbc79fe173b09ca1bdbdc839715953"
ROUTE_MAP_SHA = "4e4f89c47dd6fd535e742584c968fc50d88cb1db65f2319556396384a0985cc3"

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for c in iter(lambda: f.read(1048576), b""):
            h.update(c)
    return h.hexdigest()

def dump(p, value):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    with p.open("x") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    return sha(p)

def main():
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**2, 128*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    signal.alarm(180)
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    start = time.monotonic()
    if DEST.exists():
        raise RuntimeError("existing outcome must be inspected before rerun")
    DEST.mkdir(mode=0o700)
    scratch = None
    try:
        before_modules = set(sys.modules)
        adapter = W / "portable_pod1_runtime.py"
        assert sha(adapter) == ADAPTER_SHA
        oldmap = B / "private_path_relocation_v1/PRIVATE_EXACT_PATH_MAP_INTERNAL.json"
        assert sha(oldmap) == OLD_MAP_SHA
        inv_path = B / "dependency_disposition_v3/CURRENT_SOURCE_INVENTORY_INTERNAL.json"
        assert sha(inv_path) == SOURCE_INVENTORY_SHA
        sources = {e["path"]: e for e in json.loads(inv_path.read_text())}
        spec = importlib.util.spec_from_file_location("prepared_portable_pod1_runtime", adapter)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        manifest = json.loads(oldmap.read_text())
        manifest["parent_path_map_sha256"] = OLD_MAP_SHA
        manifest["source_code_inventory_sha256"] = SOURCE_INVENTORY_SHA
        entries = {e["path"]: e for e in manifest["files"]}
        route_path = B / "private_pipeline_payload_inventory_v1/PRIVATE_PIPELINE_ROUTE_MAPPING_INTERNAL.json"
        assert sha(route_path) == ROUTE_MAP_SHA
        routes = [e for e in json.loads(route_path.read_text()) if e["family"] == "POD1"]
        assert len(routes) == 22

        # The native init hashes CODE_LOCK; its original bytes are independently
        # bound by all22 original final task signatures, not by a new assertion.
        code_lock_rel = str(module.OUT / "CODE_LOCK.json")
        code_lock_sha = sha(R / code_lock_rel)
        native_bindings = []
        for route in routes:
            rel = route["task_receipt"]
            assert sha(R / rel) == entries[rel]["sha256"]
            native = json.loads((R / rel).read_text())
            assert native["signature"]["task"]["role"] == "final"
            assert native["signature"]["code"] == code_lock_sha
            native_bindings.append({"task_receipt": rel,
                "receipt_sha256": entries[rel]["sha256"],
                "native_signature_code_sha256": native["signature"]["code"]})
        assert code_lock_rel not in entries
        assert json.loads((R / code_lock_rel).read_text())["engine.py"] == module.NATIVE_SOURCES[module.ENGINE]
        for rel, expected in list(module.NATIVE_SOURCES.items()) + [(code_lock_rel, code_lock_sha)]:
            p = R / rel
            assert sha(p) == expected
            if rel in module.NATIVE_SOURCES:
                assert sources[rel]["sha256"] == expected
            assert rel not in entries
            record = {"path": rel, "sha256": expected, "bytes": p.stat().st_size,
                "archive_class": "PRIVATE_RUNTIME_DEPENDENCY",
                "original_absolute_aliases": sorted({str(p), str(p.resolve())})}
            manifest["files"].append(record)
            entries[rel] = record
        assert len(manifest["files"]) == 613
        manifest["scope"] = "Original608 private files plus4 original class/engine source files and native22-signature-bound CODE_LOCK; not full-study/LLM/environment or prediction replay acceptance."
        manifest["additional_code_lock_binding"] = {
            "path": code_lock_rel, "sha256": code_lock_sha,
            "original_final_task_signature_bindings": len(native_bindings)}
        manifest_path = DEST / "PRIVATE_PATH_MAP_WITH_POD1_SOURCE_INTERNAL.json"
        manifest_sha = dump(manifest_path, manifest)
        binding_sha = dump(DEST / "ORIGINAL_CODE_LOCK_BINDINGS.json", native_bindings)
        failure_sha = sha(OLD / "FAILURE.json")
        old_partial_sha = sha(OLD / "PRIVATE_PATH_MAP_WITH_POD1_SOURCE_INTERNAL.json")
        dump(DEST / "PREPARATION_DEPENDENCY_REPAIR.json", {
            "fact": "Confirmed omitted CODE_LOCK in prior private payload map; native init needs its hash.",
            "original_failure_sha256": failure_sha,
            "preserved_partial_manifest_sha256": old_partial_sha,
            "original_failure_directory": str(OLD),
            "repair": "Add original CODE_LOCK only after checking all22 original final task signature.code values and original engine SHA.",
            "native_binding_file_sha256": binding_sha,
            "no_native_algorithm_or_model_or_result_change": True,
            "failed_before_any_model_deserialization_or_prediction": True})

        needed = list(module.NATIVE_SOURCES) + [
            str(module.OUT / x) for x in ["FEATURE_SPECS.json", "PRIVATE_CURRENT_POD1_COHORT.csv", "CODE_LOCK.json"]]
        assert len(needed) == 7 and all(p in entries for p in needed)
        scratch = Path(tempfile.mkdtemp(prefix="owned_native_ast_probe_", dir=DEST)).resolve()
        root = scratch / "package"
        root.mkdir(mode=0o700)
        for rel in needed:
            src = R / rel
            assert sha(src) == entries[rel]["sha256"]
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            assert sha(dest) == entries[rel]["sha256"]
        localmap = root / "PRIVATE_PATH_MAP.json"
        shutil.copyfile(manifest_path, localmap)
        resolver, paths, tree, functions = module.prepare_runtime(root, localmap, manifest_sha)
        original_tree = ast.parse((R / module.ENGINE).read_text())
        original_functions = {n.name: n for n in original_tree.body
            if isinstance(n, ast.FunctionDef) and n.name in module.FUNCTIONS}
        assert set(original_functions) == set(functions)
        for n in tree.body:
            assert ast.dump(n, include_attributes=True) == ast.dump(original_functions[n.name], include_attributes=True)
        assert all(isinstance(n, ast.FunctionDef) for n in tree.body)
        imports_added = sorted(n for n in set(sys.modules) - before_modules
            if n.split(".")[0] in ["numpy", "pandas", "joblib", "sklearn", "scipy", "xgboost", "torch", "matplotlib"])
        assert not imports_added
        io_calls = []
        for function in tree.body:
            for node in ast.walk(function):
                if isinstance(node, ast.Call) and ast.unparse(node.func) in ["pd.read_csv", "joblib.load", "base.read", "base.sha"]:
                    io_calls.append({"native_function": function.name,
                        "native_line": node.lineno, "call": ast.unparse(node.func),
                        "redirected_via_exact_manifest_resolver": True})
        assert len(io_calls) == 6
        plan = []
        for route in routes:
            rel = route["task_receipt"]
            receipt = json.loads((R / rel).read_text())
            task = receipt["signature"]["task"]
            for key, value in route["identity"].items():
                assert task[key] == value
            bundle = resolver.relative_path(receipt["diagnostic"]["bundle_path"])
            assert bundle == route["final_model_binary"]
            base = Path(rel).parent
            pred = str(base / "PRIVATE_PREDICTIONS.csv")
            cal = str(base / "calibrator.joblib")
            for ref in [pred, cal]:
                assert entries[ref]["sha256"] == receipt["files"][Path(ref).name] == sha(R / ref)
            with (R / pred).open() as f:
                reader = csv.DictReader(f)
                assert {"excel_row", "group_hash", "y", "prob_raw", "prob_calibrated"}.issubset(reader.fieldnames)
                count = events = 0
                for row in reader:
                    count += 1
                    events += int(float(row["y"]))
            plan.append({"identity": route["identity"], "task_receipt": rel,
                "task_receipt_sha256": entries[rel]["sha256"],
                "bundle": bundle, "bundle_sha256": entries[bundle]["sha256"],
                "calibrator": cal, "calibrator_sha256": entries[cal]["sha256"],
                "expected_predictions": pred, "expected_predictions_sha256": entries[pred]["sha256"],
                "records": count, "events": events,
                "row_order": "Native PRIVATE_PREDICTIONS.csv order; original native init/keys functions",
                "atol": 1e-12, "rtol": 0, "numerical_replay_performed": False})
        assert len(plan) == 22
        function_sha = dump(DEST / "UNCHANGED_NATIVE_FUNCTIONS.json", functions)
        io_sha = dump(DEST / "NATIVE_IO_REDIRECTION_SCOPE.json", io_calls)
        plan_sha = dump(DEST / "POD1_22_ROUTE_REPLAY_PLAN_INTERNAL.json", plan)
        protected = json.loads((O / "post_reanalysis_process_review_v1/MANUSCRIPT_PROTECTION.json").read_text())["files"]
        assert len(protected) == 92 and all(sha(p) == v["sha256"] for p, v in protected.items())
        for rel in needed:
            assert sha(R / rel) == entries[rel]["sha256"]
        result = {
            "status": "POD1_PACKAGE_RUNTIME_ADAPTER_PREPARED_NATIVE_AST_UNCHANGED_NUMERICAL_REPLAY_PENDING",
            "time": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
            "adapter_sha256": sha(adapter), "preparation_code_sha256": sha(__file__),
            "path_mapper_sha256": module.PATH_MODULE_SHA,
            "source_lock_sha256": module.SOURCE_SHA,
            "manifest_sha256": manifest_sha, "files_in_exact_map": 613,
            "original_private_files": 608, "original_source_files_added": 4,
            "original_CODE_LOCK_added_with_22_native_bindings": True,
            "actual_small_copy_preflight_files": 7,
            "native_inference_functions_unchanged": 5,
            "original_AST_nodes_identical_including_attributes": True,
            "native_IO_calls_routed": 6, "frozen_final_routes_planned": 22,
            "actual_model_deserializations": 0, "numerical_prediction_replays": 0,
            "new_fits": 0, "new_bootstraps": 0,
            "numerical_library_imports_added": imports_added,
            "protected_manuscript_files_unchanged": 92,
            "preparation_not_package_or_scientific_acceptance": True,
            "scope": "Package-local input CSV/schema/hash and joblib reads surround unchanged native init/canonical/keys/logit/predict_bundle. Original engine top-level runtime/training code is not imported or executed. Custom class imports and actual predictions require a qualified admitted numerical worker.",
            "output_hashes": {"UNCHANGED_NATIVE_FUNCTIONS.json": function_sha,
                "NATIVE_IO_REDIRECTION_SCOPE.json": io_sha,
                "POD1_22_ROUTE_REPLAY_PLAN_INTERNAL.json": plan_sha},
            "peak_RSS_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            "seconds_before_cleanup": time.monotonic()-start,
            "owned_scratch": str(scratch)}
        result_sha = dump(DEST / "ADAPTER_PREPARATION.json", result)
        assert scratch.parent == DEST.resolve() and scratch.name.startswith("owned_native_ast_probe_")
        shutil.rmtree(scratch)
        dump(DEST / "OWNED_PREPARATION_SCRATCH_CLEANUP.json", {
            "preparation_sha256": result_sha, "removed_only_owned_copy": str(scratch),
            "scratch_absent": not scratch.exists(), "originals_deleted": 0,
            "seconds": time.monotonic()-start})
        print(json.dumps({k: v for k, v in result.items() if k not in ["owned_scratch", "output_hashes", "scope"]}))
    except BaseException:
        if not (DEST / "FAILURE.json").exists():
            dump(DEST / "FAILURE.json", {"traceback": traceback.format_exc(),
                "scratch_preserved": str(scratch)})
        raise

if __name__ == "__main__":
    main()

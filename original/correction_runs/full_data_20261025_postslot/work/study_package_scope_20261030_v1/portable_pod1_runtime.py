"""Package-local POD1 inference adapter around unchanged SHA-bound native functions.

Import/preflight is stdlib-only. create_native_runtime deliberately imports the
qualified numerical runtime and trusted model class code; call it only inside
an admitted finite worker. This module never fits, changes original artifacts,
loads manuscript text, or falls back to the original project path.
"""
from pathlib import Path, PurePosixPath
import ast
import builtins
import hashlib
import importlib.util
import json
import sys
import types

SOURCE_SHA = "afa0e1224717aee6b86a8ba3598c9214b24fc02028ebc8e7b4869dbcaf0874d3"
PATH_MODULE_SHA = "f452cf98fd5175dfaed06757c2fb7a26e431b90d39546fc40a912543e34bf002"
NATIVE_SOURCES = {
    "work/pod1_corrected_fixed_update_20261024_v1/engine.py":
        "7a3cc6a78b6599eb946bf94ab11b7be8bc4d7f6a2520db0b88e5f43c8659eb5d",
    "work/python_six_outcomes_20261017/donor_helpers.py":
        "409b3bb4eb201a9789f257491f6dcddfbc0c807fbe8ca67d6868c22418d653e4",
    "work/python_six_outcomes_20261017/mixed_imputer.py":
        "c4235085387f4d8b367ef8662dc213d9455dfe46d0b35d8116796ea2ebcc47db",
    "work/v2_stable_imputation_20261017/stable_imputer.py":
        "48536d164f2e401265d34d6bbc565dc78aac17f203f7eae6d1c3ccca1ce219e5",
}
ENGINE = next(iter(NATIVE_SOURCES))
FUNCTIONS = ("init", "canonical", "keys", "logit", "predict_bundle")
CLASS_MODULES = (
    ("donor_helpers", "work/python_six_outcomes_20261017/donor_helpers.py"),
    ("mixed_imputer", "work/python_six_outcomes_20261017/mixed_imputer.py"),
    ("stable_imputer", "work/v2_stable_imputation_20261017/stable_imputer.py"),
)
OUT = PurePosixPath("outputs/pod1_corrected_fixed_update_20261024_v1")

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def checked_native_ast(engine_path):
    if sha(engine_path) != NATIVE_SOURCES[ENGINE]:
        raise ValueError("native POD1 source changed")
    tree = ast.parse(Path(engine_path).read_text(), filename=str(engine_path))
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in FUNCTIONS]
    if {node.name for node in selected} != set(FUNCTIONS) or len(selected) != len(FUNCTIONS):
        raise ValueError("native function set mismatch")
    # Use original AST nodes unchanged. No fit/run/check/import/top-level ROOT
    # assignment is included. Native scientific operations stay byte-for-byte
    # represented by their original AST; dependency names are injected below.
    module = ast.Module(body=selected, type_ignores=[])
    summaries = {}
    for node in selected:
        calls = sorted({ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)})
        if any(c.split(".")[-1] in {"fit", "fit_transform", "dump", "save", "mkdir", "write_text"} for c in calls):
            raise ValueError("training or writing call in inference subset")
        summaries[node.name] = {
            "native_function_AST_sha256": hashlib.sha256(
                ast.dump(node, include_attributes=False).encode()).hexdigest(),
            "calls": calls,
            "original_line": node.lineno,
            "original_end_line": node.end_lineno,
        }
    compile(module, filename="<verified-package-native-pod1-functions>", mode="exec")
    return module, summaries

def prepare_runtime(package_root, manifest_path, expected_manifest_sha256):
    """Resolve and inspect code only; no numerical imports or model loading."""
    module_path = Path(__file__).with_name("locked_package_paths.py")
    if sha(module_path) != PATH_MODULE_SHA:
        raise ValueError("qualified path mapper changed")
    spec = importlib.util.spec_from_file_location("_aki_locked_package_paths", module_path)
    path_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(path_module)
    resolver = path_module.LockedPackagePaths(
        package_root, manifest_path, expected_manifest_sha256, SOURCE_SHA)
    paths = {}
    for relative, expected in NATIVE_SOURCES.items():
        path = resolver.resolve(relative)
        if sha(path) != expected:
            raise ValueError("package class/source hash mismatch")
        paths[relative] = path
    tree, functions = checked_native_ast(paths[ENGINE])
    for relative in [
        str(OUT / "FEATURE_SPECS.json"),
        str(OUT / "PRIVATE_CURRENT_POD1_COHORT.csv"),
        str(OUT / "CODE_LOCK.json"),
    ]:
        resolver.resolve(relative)
    return resolver, paths, tree, functions

def create_native_runtime(package_root, manifest_path, expected_manifest_sha256):
    """Load trusted package-local classes and original inference functions.

    The caller is responsible for the qualified interpreter/package versions,
    numerical-library thread settings, CPU/RAM/VRAM admission, and finite
    process ownership. This is not a general safe unpickler.
    """
    resolver, paths, tree, functions = prepare_runtime(
        package_root, manifest_path, expected_manifest_sha256)
    import numpy as np
    import pandas as pd
    import joblib
    from threadpoolctl import threadpool_limits

    # Register only SHA-bound package copies of the original custom classes.
    # Refuse a conflicting preloaded module instead of silently reusing source.
    for name, relative in CLASS_MODULES:
        path = paths[relative]
        previous = sys.modules.get(name)
        if previous is not None:
            origin = getattr(previous, "__file__", None)
            if origin is None or Path(origin).resolve() != path.resolve():
                raise ValueError("conflicting preloaded private class module: " + name)
        else:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(name, None)
                raise
        if Path(sys.modules[name].__file__).resolve() != path.resolve():
            raise ValueError("class module loaded outside the package")

    def read_json(reference):
        return json.loads(resolver.resolve(reference).read_text())

    def read_csv(reference, *args, **kwargs):
        return pd.read_csv(resolver.resolve(reference), *args, **kwargs)

    def load_state(reference, *args, **kwargs):
        return joblib.load(resolver.resolve(reference), *args, **kwargs)

    namespace = {
        "__builtins__": builtins.__dict__,
        "__name__": "_aki_package_native_pod1",
        "OUT": OUT,
        "DATA": None, "SPECS": None, "GLOBAL": None,
        "SORTKEY": None, "KEYS": None,
        "np": np,
        "pd": types.SimpleNamespace(read_csv=read_csv),
        "joblib": types.SimpleNamespace(load=load_state),
        "base": types.SimpleNamespace(read=read_json,
            sha=lambda reference: sha(resolver.resolve(reference))),
        "threadpool_limits": threadpool_limits,
    }
    exec(compile(tree, "<verified-package-native-pod1-functions>", "exec"), namespace)
    namespace["init"]()
    return types.SimpleNamespace(
        data=namespace["DATA"], specs=namespace["SPECS"],
        canonical=namespace["canonical"], keys=namespace["keys"],
        logit=namespace["logit"], predict_bundle=namespace["predict_bundle"],
        load_state=load_state, read_csv=read_csv, read_json=read_json,
        resolver=resolver, function_provenance=functions,
        numerical_versions={"numpy": np.__version__, "pandas": pd.__version__,
                            "joblib": joblib.__version__},
        training_available=False,
    )

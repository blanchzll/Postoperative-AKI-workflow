"""Source-only gates and policy calibration for the new compact-to27 strategy.

The new mainline's five original outer folds supply honest policy calibration
rows. Gates are trained inside each outer training set using its three-inner
predictions. Original gating formulas, fractions, random seed and calibration
are retained. Original paired27-to38 policies remain a separate saved analysis.
"""
from pathlib import Path
import sys
import os
import json
import time
import fcntl
import traceback

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e
import finalize_models as final
import locked_current_runtime as current
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(e.SOURCE / "work/selective_information_20261021_v1"))
import policy_core

OUT = e.OUT / "policy_current_v1"
CONTRACT = e.ROOT / "POLICY_CURRENT_LOCK_V1.json"
FAMILIES = ["LR", "DT", "RF", "SVM", "XGB", "SGBT", "KNN", "NB", "NNET"]

def read(path):
    return json.loads(Path(path).read_text())

def full27_lock(line):
    paths = list((e.SOURCE / "outputs/model_lock_20261022_v1/locked_routes" /
                  line / "preop/preop/full/champion").glob("*/MODEL_LOCK.json"))
    assert len(paths) == 1
    return paths[0], read(paths[0])

def old_full27_outer(line, fold):
    context = "outer_" + str(fold)
    d = e.SOURCE / "outputs/ensemble_continuation_20261018_v1/ensemble_results" / line / "preop/preop/full" / context
    pool = []
    for family in FAMILIES:
        path = e.SOURCE / "outputs/formal_development_20261018_v1/search_v2" / line / "preop/preop/full" / context / family / "COMPLETE.json"
        selected = read(path)["selected"]
        pool.append({
            "family":family, "inner_AP":selected["mean_AP"],
            "inner_Brier":selected["mean_Brier"],
            "candidate_id":e.legacy.canonical({"branch":"full","family":family,
                                              "parameter_candidate":selected["candidate_id"]}),
            "selection_receipt":str(path), "selection_receipt_sha256":e.sha(path),
        })
    selection = read(d / "SELECTION.json")
    for family in ["Voting", "Stacking"]:
        selected = selection["winners"][family]
        pool.append({
            "family":family, "inner_AP":selected["mean_AP"], "inner_Brier":selected["mean_Brier"],
            "candidate_id":e.legacy.canonical({"branch":"full","family":family,
                                              "parameter_candidate":selected["candidate_id"]}),
            "selection_receipt":str(d / "SELECTION.json"),
            "selection_receipt_sha256":e.sha(d / "SELECTION.json"),
        })
    best_ap = max(row["inner_AP"] for row in pool)
    possible = [row for row in pool if row["inner_AP"] >= best_ap - 1e-12]
    best_brier = min(row["inner_Brier"] for row in possible)
    chosen = min([row for row in possible if row["inner_Brier"] <= best_brier + 1e-12],
                 key=lambda row:row["candidate_id"])
    family = chosen["family"]
    if family in FAMILIES:
        path = d / (family + "_calibrated_outer.csv")
        receipt = d / "COMPLETE.json"
    else:
        directory = e.SOURCE / "outputs/ensemble_calibration_20261020_v1/calibrated_internal/candidate_calibration" / line / "preop/preop/full" / context / family
        path = directory / "PRIVATE_CALIBRATED_OUTER.csv"
        receipt = directory / "LINEAGE.json"
    assert path.exists() and receipt.exists()
    prediction = pd.read_csv(path, dtype={"group_hash":str}, float_precision="round_trip")
    return prediction, {"chosen":chosen, "source_only_pool":pool, "prediction_path":str(path),
                         "prediction_sha256":e.sha(path), "lineage_receipt":str(receipt),
                         "lineage_receipt_sha256":e.sha(receipt)}

def source_banks(line):
    # Model lock carries exact source selection and honest mainline outer bank.
    path, lock, _, _, _ = current.load(line)
    source = pd.read_csv(lock["honest_development_raw_oof"]["path"],
                         dtype={"group_hash":str}, float_precision="round_trip")
    assert e.sha(lock["honest_development_raw_oof"]["path"]) == lock["honest_development_raw_oof"]["sha256"]
    folds = []
    for fold in range(5):
        context = "outer_" + str(fold)
        held = source.loc[source.outer_fold.eq(fold)].copy()
        candidate, _ = final.selection(line, context, "RF_RFE")
        selected = candidate["oneSE"]
        assert e.sha(selected["prediction_file"]) == selected["prediction_sha256"]
        inner = np.load(selected["prediction_file"], allow_pickle=False)
        train_rows, held_rows, _ = final.context_rows(line, context)
        assert set(inner["excel_row"]) == set(train_rows)
        assert set(held.excel_row) == set(held_rows)
        assert set(inner["group_hash"]).isdisjoint(held.group_hash)
        calibrator = final.fit_calibrator(inner["y"], inner["prob_raw"])
        gate_training = final.apply_calibration(calibrator, inner["prob_raw"])
        held_calibrated = final.apply_calibration(calibrator, held.prob_raw)
        np.testing.assert_allclose(held_calibrated, held.prob_calibrated_outer_only,
                                   rtol=0, atol=1e-12)
        upgrade, lineage = old_full27_outer(line, fold)
        upgrade = upgrade.set_index("excel_row").loc[held.excel_row]
        np.testing.assert_array_equal(upgrade.y.to_numpy(), held.y.to_numpy())
        np.testing.assert_array_equal(upgrade.group_hash.to_numpy(dtype=str), held.group_hash.to_numpy(dtype=str))
        assert set(held.group_hash).isdisjoint(final.metadata().loc[train_rows].group_hash)
        folds.append((held, gate_training, upgrade.prob_calibrated.to_numpy(), lineage))
    return path, lock, source, folds

def fit_line(line):
    base_path, base_lock, source, folds = source_banks(line)
    upgrade_path, upgrade_lock = full27_lock(line)
    assert upgrade_lock["actual_input_count"] == 27
    assert set(base_lock["input_columns"]) <= set(upgrade_lock["input_columns"])
    final_gate = policy_core.fit_gate(source.prob_calibrated_final_map.to_numpy())
    accepted = []
    for fraction in [.25, .5]:
        for mode, random in [("capacity",False),("individual",False),("capacity",True)]:
            kind = "random" if random else "selective"
            directory = OUT / "locked_policies" / line / str(fraction) / mode / kind
            directory.mkdir(parents=True, exist_ok=True)
            signature = {"contract":e.sha(CONTRACT), "base_lock":e.sha(base_path),
                         "upgrade_lock":e.sha(upgrade_path), "fraction":fraction,
                         "mode":mode, "kind":kind}
            if e.qualified(directory, signature):
                accepted.append(str(directory / "POLICY_LOCK.json"))
                continue
            rows = []
            boundaries = []
            for fold, (held, gate_training, upgraded, lineage) in enumerate(folds):
                gate = policy_core.fit_gate(gate_training)
                base = held.prob_calibrated_outer_only.to_numpy()
                mask = policy_core.upgrade_mask(base, held.group_hash.astype(str),
                                                held.excel_row.astype(str), gate, fraction, mode, random)
                mixed = policy_core.mix_predictions(base, upgraded, mask)
                data = held[["excel_row","group_hash","center","y"]].copy()
                data["prob_raw"] = mixed
                data["upgraded"] = mask
                data["outer_fold"] = fold
                rows.append(data)
                boundaries.append({"outer_fold":fold,"train_n":len(gate_training),"held_n":len(held),
                                   "patient_overlap":0,"gate":gate,"upgrade_source":lineage})
            mixed_oof = pd.concat(rows,ignore_index=True)
            assert mixed_oof.excel_row.is_unique and len(mixed_oof) == base_lock["training_n"]
            calibration = final.fit_calibrator(mixed_oof.y, mixed_oof.prob_raw)
            calibrated = final.apply_calibration(calibration,mixed_oof.prob_raw)
            joblib.dump(calibration,directory/"calibrator.joblib",compress=3)
            mixed_oof.to_csv(directory/"PRIVATE_HONEST_MIXTURE_OOF.csv",index=False)
            manifest = {
                "version":"new_primary_source_policy_v1",
                "identity":{"line":line,"cohort":"preop","upgrade_fraction":fraction,"mode":mode,"kind":kind},
                "base_model":{"path":str(base_path),"sha256":e.sha(base_path)},
                "upgrade_model":{"path":str(upgrade_path),"sha256":e.sha(upgrade_path)},
                "gate":final_gate,
                "calibrator":{"path":str(directory/"calibrator.joblib"),"sha256":e.sha(directory/"calibrator.joblib")},
                "calibration_slope":float(calibration.coef_[0,0]),
                "calibration_intercept":float(calibration.intercept_[0]),
                "training_thresholds":final.thresholds(mixed_oof.y,calibrated),
                "training_n":len(mixed_oof),"training_events":int(mixed_oof.y.sum()),
                "training_rows_sha256":e.digest(sorted(mixed_oof.excel_row.tolist())),
                "raw_mixture_oof":{"path":str(directory/"PRIVATE_HONEST_MIXTURE_OOF.csv"),
                                   "sha256":e.sha(directory/"PRIVATE_HONEST_MIXTURE_OOF.csv")},
                "outer_boundaries":boundaries,
                "policy_calibration_folds":5,"constituent_gate_training_inner_folds":3,
                "patient_group_exclusion":"Each outer held row excluded from current compact selection/fitting/calibration, full27 family/parameter selection/fitting/calibration and gate training.",
                "calibration_training_metrics_unbiased":False,
                "new_target_policy_metrics_before_lock":False,
                "previous_target_evaluation_exposure":True,
                "capacity_is_batch_relative":mode=="capacity",
                "source_model_fits_added":0,
            }
            e.atomic(directory/"POLICY_LOCK.json",manifest)
            e.atomic(directory/"COMPLETE.json",{
                "signature":signature,"files":{name:e.sha(directory/name) for name in [
                    "calibrator.joblib","PRIVATE_HONEST_MIXTURE_OOF.csv","POLICY_LOCK.json"]},
            })
            accepted.append(str(directory/"POLICY_LOCK.json"))
    return accepted

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"RUN.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        contract=read(CONTRACT)
        for path,digest in contract["code_sha256"].items():assert e.sha(path)==digest
        accepted=[]
        for line in ["geography","temporal"]:
            accepted.extend(fit_line(line))
        e.atomic(OUT/"SOURCE_POLICY_LOCK_ACCEPTANCE.json",{
            "status":"PASS12_NEW_SOURCE_ONLY_POLICIES_LOCKED_TARGET_POLICY_EVALUATION_PENDING",
            "contract_sha256":e.sha(CONTRACT),
            "policies":[{"path":path,"sha256":e.sha(path)} for path in accepted],
            "new_predictive_model_fits":0,"calibration_and_gate_scope":"New mainline5outer/3inner source development only",
            "original_paired27to38_policy_replaced":False,"scientific_review_pending":True,
        })

if __name__=="__main__":
    try:
        main()
    except Exception:
        e.atomic(OUT/"FAILURE.json",{"traceback":traceback.format_exc(),"time":time.time()})
        raise


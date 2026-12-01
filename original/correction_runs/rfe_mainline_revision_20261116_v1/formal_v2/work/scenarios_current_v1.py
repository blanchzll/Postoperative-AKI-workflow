"""Original assumed RRR/uptake/workload grids under current locked primary scores."""
from pathlib import Path
import os
import sys
import json
import traceback
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dependent_evaluations_current_v1 as current
import engine as e
import numpy as np
import pandas as pd

OUT = e.OUT / "scenarios_current_v1"

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    receipts = {}
    for line in ["geography", "temporal"]:
        source = current.OUT / "subgroups" / line / "stage2_3/EVALUATION.json"
        result = current.read(source)
        meta, frame, predictions, thresholds, policies, comparisons = current.load(line)
        y = meta.y.to_numpy()
        groups = meta.group_hash.astype(str).tolist()
        records = meta.excel_row.astype(str).tolist()
        probabilities = dict(predictions)
        for name, policy in policies.items():
            _, probabilities[name], _ = current.native.route(
                policy, predictions[current.BASE], predictions[current.FULL], groups, records)
        intervals = {(row["model"], row["metric"]): row for row in result["intervals"]}
        point = {row["model"]: row for row in result["point"]}
        burdens = []
        workloads = []
        effects = []
        nontargeted = []
        for name, probability in probabilities.items():
            for rule, q in current.decision.actions(y, probability, groups, records, thresholds[name]).items():
                prefix = rule.replace("assessment_", "")
                for field in ["reviewed_n", "captured_n", "missed_n", "false_alerts_n"]:
                    assert q[field] == point[name][prefix + "_" + field]
                burdens.append(dict(model=name, rule=rule, **q))
                for fraction in [0, .5, 1]:
                    for minutes in [5, 10, 15]:
                        row = dict(model=name, rule=rule, additional_fraction=fraction,
                                   minutes_per_review=minutes, **q,
                                   **current.decision.workload(q, fraction, minutes))
                        interval = intervals[(name, prefix + "_reviewed_per1000")]
                        for field, factor in [("reviews_per1000", 1),
                                              ("additional_tests_per1000", fraction),
                                              ("review_hours_per1000", minutes / 60)]:
                            _, low, high = current.decision.scale_interval(
                                interval["estimate"], interval["lower95"], interval["upper95"], factor)
                            row[field + "_lower95"] = low
                            row[field + "_upper95"] = high
                        workloads.append(row)
                nontargeted.append(dict(model=name, rule=rule, n=q["n"], events=q["events"],
                                        algorithm_alerts=q["reviewed_n"],
                                        **current.decision.matched_nontargeted(q)))
                interval = intervals[(name, prefix + "_captured_per1000")]
                for rrr in [-.1, 0, .1, .2, .3]:
                    for uptake in [.5, .75, 1]:
                        values = current.decision.effect(q, rrr, uptake)
                        _, low, high = current.decision.scale_interval(
                            interval["estimate"], interval["lower95"], interval["upper95"], rrr * uptake)
                        effects.append(dict(model=name, rule=rule, assumed_RRR=rrr, assumed_uptake=uptake,
                                            **values,
                                            conditional_sampling_lower95=low if values["probability_assumption_compatible"] else None,
                                            conditional_sampling_upper95=high if values["probability_assumption_compatible"] else None,
                                            assumption_uncertainty_not_in_interval=True))
        directory = OUT / line
        directory.mkdir(exist_ok=True)
        for filename, rows in [("OPERATING_BURDEN.csv", burdens), ("WORKLOAD_SCENARIOS.csv", workloads),
                               ("HYPOTHETICAL_PREOPERATIVE_EFFECT_ONLY.csv", effects),
                               ("MATCHED_NONTARGETED_ANALYTIC_EXPECTATION.csv", nontargeted)]:
            pd.DataFrame(rows).to_csv(directory / filename, index=False)
        receipts[line] = {"new_primary_count": 7 if line == "geography" else 2,
                          "operating_rows": len(burdens), "workload_rows": len(workloads),
                          "hypothetical_effect_rows": len(effects),
                          "interval_source": str(source), "interval_source_sha256": e.sha(source),
                          "files": {q.name: e.sha(q) for q in directory.glob("*.csv")}}
    e.atomic(OUT / "NUMERICAL_ACCEPTANCE.json", {
        "status": "PASS_CURRENT_PRIMARY_ORIGINAL_ASSUMPTION_GRIDS_REVIEW_REQUIRED",
        "code_sha256": e.sha(__file__), "native_decision_math_sha256": e.sha(current.decision.__file__),
        "new_model_fits": 0, "new_bootstrap_draws": 0, "original2000_current_intervals_reused": True,
        "original_paired27_to38_results_unchanged": True, "null_and_harm_scenarios_retained": True,
        "real_treatment_effect_estimated": False, "line_results": receipts})

if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        e.atomic(OUT / "FAILURE.json", {"traceback": traceback.format_exc()})
        raise

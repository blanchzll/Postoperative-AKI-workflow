"""Explicit strict and tied-optimal choice probabilities from frozen integrals."""
from pathlib import Path
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import resource_current_v1 as r
import numpy as np
import pandas as pd

OUT=r.e.OUT/"choice_consistency_current_v1"

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    latest=r.read(r.ROOT.parent/"LATEST_RESOURCE_ANALYSIS.json")
    assert r.e.sha(latest["acceptance"])==latest["sha256"]
    acceptance=r.read(latest["acceptance"])
    assert acceptance["independent_integer_Beta_all2000_verified_binary_jobs"]==8
    rows=[]
    for job in r.jobs():
        source=r.OUT/r.job_identity(job)
        payload=np.load(source/"SAMPLES_PRIVATE.npz",allow_pickle=False)
        values=payload["probability"]
        n=int(payload["n"][0])
        if job["kind"]=="binary":
            profiles=[{"budget_percent":budget,"family":family["id"]}
                      for budget in [5,10,15,20,25,30] for family in r.FAMILIES]
            names=r.BINARY_METRICS
            index={name:position for position,name in enumerate(names)}
            win=values[:,:,index["p_win"]]
            tie=values[:,:,index["p_tie"]]
            loss=values[:,:,index["p_loss"]]
            infeasible=values[:,:,index["p_infeasible"]]
            feasible=1-infeasible
            metrics={
                "base_unique_best_available":loss+infeasible,
                "extra_unique_best_available":win,
                "base_in_optimal_available_set":loss+tie+infeasible,
                "extra_in_optimal_available_set":win+tie,
                "tie_when_extra_feasible":tie,
                "extra_infeasible":infeasible,
                "base_strictly_better_given_extra_feasible":loss/feasible,
                "base_at_least_equal_given_extra_feasible":(loss+tie)/feasible,
                "extra_strictly_better_given_feasible":win/feasible,
            }
            np.testing.assert_allclose(loss+infeasible+win+tie,1,rtol=0,atol=1e-11)
        else:
            profiles=[{"budget_percent":budget,"family":family["id"]}
                      for budget in [10,20] for family in r.FAMILIES]
            index={name:position for position,name in enumerate(r.THREE_METRICS)}
            a=values[:,:,index["p_unique_best_compact"]]
            b=values[:,:,index["p_unique_best_full27"]]
            c=values[:,:,index["p_unique_best_endop38"]]
            ab=values[:,:,index["p_tie_compact_full27"]]
            ac=values[:,:,index["p_tie_compact_endop38"]]
            bc=values[:,:,index["p_tie_full27_endop38"]]
            abc=values[:,:,index["p_tie_all"]]
            metrics={
                "compact_unique_best_available":a,
                "main27_unique_best_available":b,
                "endop38_unique_best_available":c,
                "compact_in_optimal_available_set":a+ab+ac+abc,
                "main27_in_optimal_available_set":b+ab+bc+abc,
                "endop38_in_optimal_available_set":c+ac+bc+abc,
                "any_tie_at_best":ab+ac+bc+abc,
                "full27_infeasible":values[:,:,index["p_infeasible_full27"]],
                "endop38_infeasible":values[:,:,index["p_infeasible_endop38"]],
            }
            np.testing.assert_allclose(a+b+c+ab+ac+bc+abc,1,rtol=0,atol=1e-11)
        for position,profile in enumerate(profiles):
            for metric,array in metrics.items():
                valid=array[1:,position]
                assert np.isfinite(valid).all()
                assert float(valid.min())>=-1e-10 and float(valid.max())<=1+1e-10
                lower,upper=np.quantile(valid,[.025,.975],method="linear")
                rows.append({
                    "kind":job["kind"],"line":job["line"],"comparison":job["comparison"],
                    "mode":job["mode"],"role":job["role"],"n":n,
                    **profile,"metric":metric,"estimate":float(array[0,position]),
                    "lower95":float(lower),"upper95":float(upper),
                    "valid_patient_replicates":2000,
                    "parameter_law_grade":"ANALYST_SPECIFIED_CONDITIONAL",
                })
    pd.DataFrame(rows).to_csv(OUT/"CHOICE_CONSISTENCY.csv",index=False)
    r.save(OUT/"NUMERICAL_ACCEPTANCE.json",{
        "status":"PASS_EXPLICIT_CURRENT_CHOICE_CONSISTENCY_FROM_FROZEN_EXACT_INTEGRALS",
        "source_acceptance_sha256":latest["sha256"],"code_sha256":r.e.sha(__file__),
        "source_numeric_samples_unchanged":True,"new_predictive_fits":0,
        "strict_and_tied_optimal_membership_separate":True,
        "uncertain_action_selection_assumption":"Affordable actions only; affordability known before acquisition. Baseline remains available. No extra tie-breaking preference introduced.",
        "CI":"Patient bootstrap applied to each per-draw derived sum; marginal CI bounds never added",
        "MC_precision_limit_profiles_retained":acceptance["auxiliary_MC_precision_failed_profiles"],
        "output_sha256":r.e.sha(OUT/"CHOICE_CONSISTENCY.csv"),
        "scientific_review_pending":True,
    })
    (OUT/"DEFINITION_ZH.md").write_text(
        "# 参数概率与选择一致性\n\n"
        "给定参数分布和固定病例风险排序，计算原方案仍属于最优可行方案集合的概率，并分别给出独占最优与并列最优。所有方案均列出相同指标，因此可以核对任一既有选择。\n\n"
        "严格最优使用唯一胜出概率。允许并列时，使用该方案属于最优集合的概率。并列成员概率可以重叠。二方案另报告新增采集可行条件下的胜出概率和预算不可行概率。\n\n"
        "主分布为分析者指定的成本情景。概率描述给定这些假设时的选择稳定性，真实医院发生频率需要匹配的流程成本资料。预算不可行时的比较假定采集前已知可负担性。评价目标为既有记录事件捕获。\n\n"
        "患者区间由原2000次重采样中逐次计算的组合概率得到。两个辅助MonteCarlo精度未达标情景完整保留，精确CDF积分和独立整数Beta复算另有证据。\n"
    )

if __name__=="__main__":
    main()


"""Run a simulated prevention trial using an auditable, INSPIRE-based baseline-risk anchor."""
from dataclasses import dataclass
import csv
import hashlib
import inspect
import json
import math
from pathlib import Path
import runpy
import sys
import textwrap

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
REVISION = HERE.parent
PROJECT = REVISION.parents[2]
INSPIRE_MODEL = REVISION / "code/inspire_paired_refit.py"
ACCEPTED_SHA = "f3e18a42cfa6dbdf478a3e44b64b41b59b554abf0aaa67839e8b0c29e4423b96"
OLD = PROJECT / "outputs/public_eligibility_refinement_20261022_v1"
ALPHA = .05
SEED = 20261125
REPLICATES = 30000
Z = norm.ppf(1 - ALPHA / 2)


def sha(f):
    with f.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def retrieve_rankings():
    # Re-expose the local, hash-verified model's scores in memory at the
    # precise point before paired metrics, leaving the archived code read-only.
    assert sha(INSPIRE_MODEL) == ACCEPTED_SHA
    ns = runpy.run_path(str(INSPIRE_MODEL))
    code = textwrap.dedent(inspect.getsource(ns["main"]))
    delimiter = '    aggs=runpy.run_path('
    assert code.count(delimiter) == 1
    prefix = code.split(delimiter)[0].replace("def main():", "def replay():", 1)
    prefix += "    return m.iloc[test], p.iloc[test], orders, scores, labels\n"
    exec(compile(prefix, str(INSPIRE_MODEL), "exec"), ns)
    m, p, orders, scores, labels = ns["replay"]()
    assert (len(m), sum(labels)) == (2418, 101)
    assert p.op_id.to_numpy().tolist() == m.op_id.to_numpy().tolist() if "op_id" in p else p.index.to_list() == m.op_id.to_list()
    expected = {"compact9": 48, "expanded17": 53, "operation_end23": 59}
    k = (20 * len(m) + 99) // 100
    assert k == 484
    from sklearn.metrics import roc_auc_score, average_precision_score
    prior = json.loads((REVISION / "external/inspire_paired_refit/VERIFICATION.json").read_text())
    for name, order in orders.items():
        assert int(labels[order[:k]].sum()) == expected[name]
        np.testing.assert_allclose([roc_auc_score(labels,scores[name]), average_precision_score(labels,scores[name])],
            [prior["metrics"][name]["AUROC"], prior["metrics"][name]["AP"]], atol=1e-12, rtol=0)
    return m, p, orders, labels, k


def retrieve_endpoints(m, p, labels):
    locked = json.loads((OLD / "PUBLIC_ENDPOINT_RULE_LOCK.json").read_text())
    receipt = json.loads((OLD / "PUBLIC_ENDPOINT_COUNTS.json").read_text())
    lab_path = OLD / "PRIVATE_WINDOWED_LABS.csv.gz"
    assert sha(lab_path) == receipt["source_and_output_sha256"][lab_path.name]
    source = PROJECT / "work/public_eligibility_refinement_20261022_v1/creatinine_endpoint.py"
    assert sha(source) == locked["code_sha256"][source.name]
    derive = runpy.run_path(str(source))["derive_endpoint"]
    labs = pd.read_csv(lab_path)
    labs = labs.loc[labs.subject_id.isin(m.subject_id) & labs.item_name.eq("creatinine")]
    groups = {int(s):list(g[["chart_time","value"]].itertuples(index=False,name=None))
              for s,g in labs.groupby("subject_id")}
    p = p.reset_index()
    assert np.array_equal(p.subject_id, m.subject_id)
    records = []
    for row in p.itertuples(index=False):
        end = min(row.opend_time + 10080, row.discharge_time)
        death = row.inhosp_death_time
        if pd.notna(death) and row.opend_time <= death < end:
            end = death
        early = min(row.opend_time + 4320, end)
        prior = groups.get(row.subject_id, [])
        a = derive(prior, row.opstart_time, row.opend_time, early)
        b = derive(prior, row.opstart_time, row.opend_time, end)
        if a["y_scr"] is not None:
            assert b["stage_scr"] >= a["stage_scr"]
        icu = pd.notna(row.icuin_time) and row.opend_time <= row.icuin_time <= min(row.discharge_time,row.opend_time+1440)
        death_in_stay = pd.notna(death) and row.opend_time <= death <= row.discharge_time
        los = (row.discharge_time-row.opend_time)/1440
        assert los>=0
        records.append((a["stage_scr"], b["stage_scr"], b["y_scr"], a["usable_post_n"], icu, death_in_stay,los))
    src = pd.DataFrame(records,columns=["stage72","stage7d","aki7d","post_screatinine_count","icu24",
                                             "death_in_stay","los_days"])
    np.testing.assert_array_equal(src.aki7d, labels)
    np.testing.assert_array_equal(src.stage7d, m.stage_scr)
    prior_rrt = pd.to_numeric(m.recorded_prior_RRT_positive,errors="raise")
    assert set(prior_rrt.unique()) <= {0,1}
    src["prior_rrt_pos"] = prior_rrt.to_numpy(dtype=bool)
    return src


def wilson(x, n):
    p = x/n
    den = 1 + Z*Z/n
    mid = (p+Z*Z/(2*n))/den
    radius = Z*math.sqrt(p*(1-p)/n + Z*Z/(4*n*n))/den
    return mid-radius,mid+radius


def describe(name, frame):
    eligible = frame.loc[~frame.prior_rrt_pos]
    observable = eligible.loc[eligible.stage72.notna()]
    n, events = len(observable), int(observable.stage72.ge(2).sum())
    assert n>0 and n<=len(eligible) and events>0
    low,high = wilson(events,n)
    return {"list": name, "ranked_n":len(frame), "known_prior_rrt_excluded":int(frame.prior_rrt_pos.sum()),
      "eligibility_n":len(eligible), "sCr72_observed":n, "sCr72_unobserved":len(eligible)-n,
      "stage23_72h_observed":events, "stage23_72h_risk_observable":events/n,
      "risk_wilson95":[low,high], "full_eligibility_observed_event_fraction":events/len(eligible),
      "sCr72_at_least_two_measurements":int(eligible.post_screatinine_count.ge(2).sum()),
      "stage23_7d":int(eligible.stage7d.ge(2).sum()), "observed_icu_admissions24h":int(eligible.icu24.sum()),
      "observed_index_hospital_deaths":int(eligible.death_in_stay.sum()),
      "remaining_los_days_median":float(eligible.los_days.median()),
      "remaining_los_days_iqr":[float(x) for x in eligible.los_days.quantile([.25,.75])]}


@dataclass(frozen=True)
class Scenario:
    name: str
    baseline: float
    odds_ratio: float
    realised: float

    @property
    def treatment(self):
        full = self.odds_ratio*self.baseline/(1-self.baseline+self.odds_ratio*self.baseline)
        return self.baseline - self.realised*(self.baseline-full)


def group_size(p0, p1, power):
    delta = abs(p0-p1)
    if delta == 0:
        return None
    p_avg = (p0+p1)/2
    term = Z*math.sqrt(2*p_avg*(1-p_avg)) + norm.ppf(power)*math.sqrt(p0*(1-p0)+p1*(1-p1))
    return math.ceil((term/delta)**2)


def rejection_rate(n, p0, p1, rng):
    a = rng.binomial(n,p0,REPLICATES)
    b = rng.binomial(n,p1,REPLICATES)
    pooled = (a+b)/(2*n)
    se = np.sqrt(2*pooled*(1-pooled)/n)
    diff = (a-b)/n
    return float(np.mean(np.abs(diff) > Z*se)), float(diff.mean())


def main():
    m,p,orders,labels,k=retrieve_rankings()
    endpoints=retrieve_endpoints(m,p,labels)
    views=[describe("all_held_out",endpoints)] + [describe(name,endpoints.iloc[order[:k]]) for name,order in orders.items()]
    target=next(v for v in views if v["list"]=="operation_end23")
    p0=target["stage23_72h_risk_observable"]
    lo,hi=target["risk_wilson95"]
    assumptions={"half_observed_risk":p0/2,"wilson_lower":lo,"observed_risk":p0,"wilson_upper":hi,"double_observed_risk":p0*2}
    scenarios=[Scenario(name,risk,odds,h) for name,risk in assumptions.items()
               for odds in (.4,.57,.79,1.) for h in (.5,.75,1.)]
    output=[]
    for x in scenarios:
        difference=x.baseline-x.treatment
        n80,n90=group_size(x.baseline,x.treatment,.8),group_size(x.baseline,x.treatment,.90)
        output.append(dict(baseline_scenario=x.name,usual_care_risk=x.baseline,external_OR=x.odds_ratio,
                           realised_effect_fraction=x.realised,bundle_risk=x.treatment,
                           risk_reduction_percentage_points=100*difference,projected_fewer_per_1000_screen_positive=1000*difference,
                           projected_fewer_per_1000_surgeries_if_20pct_treated=200*difference,
                           scenario_nnt=None if difference==0 else 1/difference,
                           n_total_80pct=None if n80 is None else 2*n80,n_total_90pct=None if n90 is None else 2*n90))
    primary=next(x for x in output if (x["baseline_scenario"],x["external_OR"],x["realised_effect_fraction"])==("observed_risk",.57,1.))
    sizes=sorted({500,1000,2000,4000,primary["n_total_80pct"],primary["n_total_90pct"]})
    iterations=[]
    rng=np.random.default_rng(SEED)
    for n in sizes:
        power,rd=rejection_rate(n//2,p0,primary["bundle_risk"],rng)
        null,_=rejection_rate(n//2,p0,p0,rng)
        iterations.append({"trial_total_n":n,"sim_trials_per_condition":REPLICATES,
                           "estimated_power":power,"simulated_mean_absolute_reduction":rd,"null_rejection_rate":null})
    assert len(output)==60 and all(x["bundle_risk"]<=x["usual_care_risk"] for x in output)
    assert all(x["n_total_80pct"] is None for x in output if x["external_OR"]==1)
    assert abs(primary["usual_care_risk"] - primary["bundle_risk"] -
               primary["projected_fewer_per_1000_screen_positive"]/1000) < 1e-12
    assert all(abs(x["simulated_mean_absolute_reduction"] -
                   (p0-primary["bundle_risk"])) < .002 for x in iterations)
    pd.DataFrame(output).to_csv(HERE/"SCENARIOS.csv",index=False,float_format="%.7f")
    pd.DataFrame(iterations).to_csv(HERE/"POWER_SIMULATION.csv",index=False,float_format="%.6f")
    (HERE/"OBSERVED_BASELINE.json").write_text(json.dumps(views,indent=2)+"\n")
    record={"status":"PASS","trial_type":"assumption_based_monte_carlo_trial_design","observed_actual_policy_assignment":False,
            "effect_learned_from_INSPIRE":False,"protocol_sha256":sha(HERE/"PROTOCOL.md"),"replayed_source_sha256":ACCEPTED_SHA,
            "same_public_refit_holdout":len(m),"original_recorded_AKI_match":int(sum(labels)),
            "primary":primary,"scenarios":len(output),"seed":SEED,
            "power_at_primary_80pct_sample_size":next(x for x in iterations if x["trial_total_n"]==primary["n_total_80pct"]),
            "power_at_primary_90pct_sample_size":next(x for x in iterations if x["trial_total_n"]==primary["n_total_90pct"])}
    (HERE/"VERIFICATION.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"observed":target,**record},indent=2))


if __name__=="__main__":
    main()

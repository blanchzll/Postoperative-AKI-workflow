"""Endpoint-aligned and pooled-effect sensitivities added without altering the locked run."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import subprocess

from run_scenarios import Scenario, group_size, rejection_rate, sha

HERE = Path(__file__).resolve().parent
MAIN_TRIAL = "https://pubmed.ncbi.nlm.nih.gov/41242333/"
APPENDIX = "https://ars.els-cdn.com/content/image/1-s2.0-S0140673625017179-mmc1.pdf"
IPD = "https://doi.org/10.1007/s00134-026-08399-1"


def main():
    pdf = HERE / "sources/BigpAK2_appendix.pdf"
    extract = "from pypdf import PdfReader; import sys; print(PdfReader(sys.argv[1]).pages[17].extract_text())"
    page_text = subprocess.check_output(["/usr/bin/python3", "-B", "-c", extract, str(pdf)],text=True)
    appendix = " ".join(page_text.split())
    assert "Serum creatinine 37 (6·3) 59 (10·0) 0·60 (0·39, 0·94) 0·016" in appendix
    baseline_path = HERE / "OBSERVED_BASELINE.json"
    observed = json.loads(baseline_path.read_text())
    target = next(row for row in observed if row["list"]=="operation_end23")
    p0 = target["stage23_72h_risk_observable"]
    assert (target["stage23_72h_observed"],target["sCr72_observed"]) == (12,482)
    source_parameters = [
        ("BigpAK2_creatinine_S10",APPENDIX,.60,.39,.94),
        ("BigpAK2_full_KDIGO",MAIN_TRIAL,.57,.40,.79),
        ("pooled_four_RCTs_full_KDIGO",IPD,.55,.44,.70),
        ("null","",1.,1.,1.),
    ]
    records=[]
    for source,url,point,lower,upper in source_parameters:
        for label,ratio in [("stronger_effect",lower),("point_assumption",point),("weaker_effect",upper)] if point!=1 else [("point_assumption",point)]:
            for realised in (0.5,0.75,1):
                s = Scenario("observed",p0,ratio,realised)
                pp = group_size(p0,s.treatment,.80)
                records.append({"source":source,"source_url":url,"effect_scenario":label,
                    "odds_ratio":ratio,"realised_effect_fraction":realised,"historical_anchor":p0,
                    "simulated_intervention_risk":s.treatment,"fewer_events_per_1000_screen_positive":1000*(p0-s.treatment),
                    "fewer_events_per_1000_all_surgeries_if_20pct_treated":200*(p0-s.treatment),
                    "total_randomised_for_80pct_power":None if pp is None else 2*pp})
    assert len(records)==30
    subset=pd.DataFrame(records)
    subset.to_csv(HERE/"EFFECT_SOURCE_SENSITIVITY.csv",index=False,float_format="%.7f")
    point=next(x for x in records if x["source"]=="BigpAK2_creatinine_S10" and x["effect_scenario"]=="point_assumption" and x["realised_effect_fraction"]==1)
    n=point["total_randomised_for_80pct_power"]
    rng=np.random.default_rng(20261126)
    pow_est,rd=rejection_rate(n//2,p0,point["simulated_intervention_risk"],rng)
    assert abs(pow_est-.8)<.025 and abs(rd-(p0-point["simulated_intervention_risk"]))<.001
    receipt={"status":"PASS","appendix_sha256":sha(pdf),"observed_baseline_sha256":sha(baseline_path),
         "appendix_page_printed":17,"appendix_page_pdf":18,"point_creatinine_sensitivity":point,
         "simulated_power_at_the_sample_size":pow_est,"replicates":30000,"seed":20261126,
         "pooled_IPD_includes_BigpAK2":True,"creatinine_endpoint_aligned_more_closely":True,
         "observed_effect_for_model_selected_population":False}
    (HERE/"EFFECT_SOURCE_VERIFICATION.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    main()

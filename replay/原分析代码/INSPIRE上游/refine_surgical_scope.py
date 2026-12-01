"""Canonical replay of the initial inline semantic refinement; no model scores."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from classify_pcs import classify_pcs
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/public_eligibility_refinement_20261022_v1"
OLD=ROOT/"outputs/public_eligibility_20261021_v1"
DIAG=Path("/restricted/physionet.org/files/inspire/1.4.2/diagnosis.csv.gz")
def refine_candidates(ops,diagnoses):
 coded=ops.copy();c=[classify_pcs(s) for s in coded.icd10_pcs]
 coded["organ"]=[q["organ"] for q in c]
 coded=coded.loc[[q["eligible"] for q in c]].copy()
 coded["pcs"]=coded.icd10_pcs.astype(str).str.strip().str.upper().str[:5]
 diagnoses=diagnoses.copy()
 diagnoses["chart_time"]=pd.to_numeric(diagnoses.chart_time,errors="coerce")
 by={pid:q for pid,q in diagnoses[diagnoses.subject_id.isin(set(coded.subject_id))].groupby("subject_id",sort=False)}
 kept=[];profile=[]
 conditions={"coded_diabetes":{"E10","E11","E12","E13","E14"},"coded_hypertension":{"I10","I11","I12","I13","I15"}}
 for r in coded.itertuples(index=False):
  q=by.get(r.subject_id)
  if q is None:continue
  pre=q[q.chart_time.ge(r.admission_time)&q.chart_time.le(r.opstart_time)]
  cancer={"C16"} if r.organ=="gastric" else {"C18","C19","C20"}
  if not pre.icd10_cm.astype(str).str[:3].isin(cancer).any():continue
  kept.append(r.op_id)
  all_prior=set(q.loc[q.chart_time.le(r.opstart_time),"icd10_cm"].astype(str).str[:3])
  same=set(pre.icd10_cm.astype(str).str[:3])
  z={"op_id":r.op_id,"subject_id":r.subject_id}
  for name,valid in conditions.items():
   z["prior_"+name]=bool(all_prior&valid);z["same_admission_"+name]=bool(same&valid)
  z["prior_coded_ischemic_heart_disease"]=bool(all_prior&{"I20","I21","I22","I23","I24","I25"})
  z["prior_coded_heart_failure"]=bool(all_prior&{"I50"})
  profile.append(z)
 result=coded[coded.op_id.isin(kept)].sort_values(["subject_id","opstart_time","op_id"],kind="stable")
 return result,pd.DataFrame(profile)
def replay():
 expected=json.loads((OLD/"AUDIT.json").read_text())
 for f,h in expected["private_output_sha256"].items():assert hashlib.sha256((OLD/f).read_bytes()).hexdigest()==h
 ops=pd.read_csv(OLD/"PRIVATE_CANDIDATE_OPERATIONS.csv")
 diag=pd.read_csv(DIAG,dtype={"icd10_cm":str})
 live,profile=refine_candidates(ops,diag)
 original=pd.read_csv(OUT/"PRIVATE_ANATOMICALLY_CONCORDANT_OPERATIONS.csv")
 first=pd.read_csv(OUT/"PRIVATE_FIRST_OPERATION_PROFILE.csv")
 assert live.op_id.tolist()==original.op_id.tolist()
 assert live.drop_duplicates("subject_id",keep="first").op_id.tolist()==first.op_id.tolist()
 assert len(live)==6843 and len(first)==6754
 for c in profile:
  if c not in ["op_id","subject_id"]:
   a=profile.set_index("op_id")[c].sort_index()
   b=original.set_index("op_id")[c].sort_index()
   assert a.tolist()==b.tolist(),c
 report={"status":"PASS_saved_source_replay_matches_initial_inline_execution","records":len(live),"first_patients":len(first),"profile_columns_replayed":len(profile.columns)-2,
   "code_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name("classify_pcs.py")]},
   "no_original_outputs_rewritten":True,"no_AKI_or_model_scores":True}
 (OUT/"SURGICAL_REPLAY_ACCEPTANCE.json").write_text(json.dumps(report,indent=2))
 print(json.dumps(report))
if __name__=="__main__":replay()

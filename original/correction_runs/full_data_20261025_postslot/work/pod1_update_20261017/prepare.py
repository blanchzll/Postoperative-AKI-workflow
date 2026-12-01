"""Restricted frozen splits, observed endpoint, training-only branch/fold imputation."""
from pathlib import Path
import json,hashlib,sys,time,os
import pandas as pd,numpy as np,joblib
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"outputs/pod1_update_20261017";CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"work/python_six_outcomes_20261017"))
sys.path.insert(0,str(ROOT/"work/v2_stable_imputation_20261017"))
from stable_imputer import StableMixedImputer
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def writej(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+chr(10))
def cache_job(line,branch,p):
 proto=json.loads((OUT/"protocol.json").read_text());sp=proto["branches"][branch]
 d=OUT/line/"imputed"/branch/p["name"];d.mkdir(parents=True,exist_ok=True)
 source=OUT/line/"pairs"/branch/(p["name"]+".joblib")
 sig={"source_sha256":sha(source),"protocol_sha256":sha(OUT/"protocol.json"),"method":proto["imputation"][line],"branch":branch,"line":line,"pair":p["name"]}
 if (d/"SUCCESS.json").exists():
  assert json.loads((d/"SUCCESS.json").read_text())==sig;return
 data=joblib.load(source);cols=sp["num"]+sp["cat"]
 assert not set(cols)&{"pod23","y","stage","clinical_y","pod23_relative_AKI","first_detection_category","center","surgery_date"}
 imp=StableMixedImputer(sp,proto["imputation"][line],seed=42,iterations=5,trees=200,neighbors=5,threads=1)
 train=data["train"][cols];valid=data["valid"][cols]
 keys=lambda m:(m.group_hash.astype(str)+"|"+m.excel_row.astype(str)).tolist()
 tr=imp.fit_transform(train,keys(data["train_meta"]));va=imp.transform(valid,keys(data["valid_meta"]))
 for x,z in [(train,tr),(valid,va)]:
  assert not z.isna().any().any()
  for c in cols:
   observed=x[c].notna()
   if c in sp["cat"]:assert np.array_equal(x.loc[observed,c],z.loc[observed,c])
   else:np.testing.assert_allclose(x.loc[observed,c],z.loc[observed,c],rtol=0,atol=0)
 joblib.dump({"train":tr,"valid":va,"train_meta":data["train_meta"],"valid_meta":data["valid_meta"],"spec":sp},d/"data.joblib",compress=3)
 joblib.dump(imp,d/"state.joblib",compress=3);writej(d/"SUCCESS.json",sig)
def category(v):
 if pd.isna(v):return None
 try:
  n=float(v);assert n.is_integer();return str(int(n))
 except ValueError:return str(v).strip()
def bridge_observed_predictors(b,proto):
 source_lock=ROOT/"outputs/v4_development_inputs_20261018/SOURCE_LOCK.json"
 assert sha(source_lock)==proto["source_lock_sha256"]
 for rel,h in json.loads(source_lock.read_text())["input_sha256"].items():assert sha(source_lock.parent/rel)==h
 latest_path=source_lock.parent/"full_source_endop_features.csv";ledger_path=source_lock.parent/"SURGICAL_TEXT_RECOVERY_LEDGER.csv"
 latest=pd.read_csv(latest_path,float_precision="round_trip").set_index("excel_row")
 ledger=pd.read_csv(ledger_path).set_index("excel_row")
 before=b.set_index("excel_row")["SurgicalApproach"].map(category)
 after=latest.loc[before.index,"SurgicalApproach"].map(category)
 changed=~(before.eq(after)|(before.isna()&after.isna()));rows=before.index[changed].astype(int).tolist()
 assert set(rows)==set(ledger.index)&set(before.index) and len(rows)==11
 assert before.loc[rows].isna().all() and after.loc[rows].notna().all()
 assert after.loc[rows].equals(ledger.loc[rows,"feature_category"].rename("SurgicalApproach"))
 b=b.copy();b["SurgicalApproach"]=b["SurgicalApproach"].astype("object")
 for r in rows:b.loc[b.excel_row.eq(r),"SurgicalApproach"]=after.loc[r]
 writej(OUT/"PREDICTOR_SOURCE_BRIDGE.json",{"status":"PASS_only_source_documented_surgical_text_recoveries",
  "source_lock_sha256":sha(source_lock),"clinical_source_sha256":proto["source_sha256"],
  "latest_features_sha256":sha(latest_path),"recovery_ledger_sha256":sha(ledger_path),
  "feature":"SurgicalApproach","eligible_recovery_rows":rows,"changed_n":len(rows),
  "feature_categories":after.loc[rows].value_counts().astype(int).to_dict(),
  "recovered_values_are_literal_categories_not_guessed_numeric_codes":True,
  "endpoint_membership_patient_groups_and_all_other_observed_values_unchanged":True})
 return b

def main():
 proto=json.loads((OUT/"protocol.json").read_text());source=ROOT/proto["source"];assert sha(source)==proto["source_sha256"]
 a=pd.read_csv(source,dtype={"group_hash":str});b=a.loc[a.strict_POD1_secondary_cohort.eq(True)].copy()
 assert len(b)==2947 and b.pod23_relative_AKI.sum()==39
 assert b[["base","pod1","pod23"]].notna().all().all()
 assert (b.pod1_ratio<1.5).all() and (b.pod1_delta_baseline<26.5).all()
 b["clinical_y"]=b.y;b["y"]=b.pod23_relative_AKI.astype(int)
 b=bridge_observed_predictors(b,proto)
 dates=pd.to_datetime(b.surgery_date,format="mixed",errors="coerce")
 assert dates.notna().all()
 old_parse=pd.to_datetime(b.surgery_date,errors="coerce")
 b["POD1_sampling_date_inferred"]= (dates+pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
 b["POD23_sampling_date_low_inferred"]=(dates+pd.Timedelta(days=2)).dt.strftime("%Y-%m-%d")
 b["POD23_sampling_date_high_inferred"]=(dates+pd.Timedelta(days=3)).dt.strftime("%Y-%m-%d")
 b.to_csv(OUT/"eligible_cohort.csv",index=False)
 writej(OUT/"date_parse_acceptance.json",{"mixed_format_usable":int(dates.notna().sum()),"default_parser_usable":int(old_parse.notna().sum()),"rows_affected_by_display_parser":int((dates.notna()&old_parse.isna()).sum()),"partitions_rebuilt_from_corrected_source":True,"prediction_inputs_use_dates":False,"note":"New inferred sample date columns repair display parsing; POD categories still do not establish actual clock times."})
 flow=a.assign(eligible=a.strict_POD1_secondary_cohort.eq(True)).groupby(["center","eligible"]).agg(n=("excel_row","size"),original_clinical_AKI=("y","sum"))
 flow.to_csv(OUT/"sampling_eligibility_by_hospital.csv")
 # Clinical codebook normalized without frequencies or outcomes.
 for c in proto["branches"]["matched_pod1"]["cat"]:
  b[c]=b[c].map(category)
  assert set(b[c].dropna())<=set(proto["branches"]["matched_pod1"]["cat_levels"][c])
 b=b.set_index("excel_row",drop=False)
 alljobs=[];allcounts=[]
 for line,oldstage in [("geography","preop_outcomes_python_20261017"),("temporal","preop_temporal_python_20261017")]:
  manifest=json.loads((ROOT/"outputs"/oldstage/"fold_inputs/fold_manifest.json").read_text())
  final=next(p for p in manifest["pairs"] if p["role"].startswith("heldout"))
  split={}
  for side in ["train","valid"]:
   meta=pd.read_csv(ROOT/final["files"][side+"_meta"]["path"],dtype={"group_hash":str})
   split[side]=set(meta.excel_row)&set(b.index)
  assert not set(b.loc[list(split["train"]),"group_hash"])&set(b.loc[list(split["valid"]),"group_hash"])
  used=split["train"]|split["valid"]
  writej(OUT/(line+"_exclusions.json"),{"POD1_eligible_not_in_original_line":sorted(set(b.index)-used),"reason":"Preserve original group-safe line membership; no reassignment"})
  lp=OUT/line;lp.mkdir(mode=0o700,exist_ok=True);pairs=[]
  for branch in proto["branches"]:
   eligible=set(b.loc[b.anesthesia_complete.eq(True)].index) if branch.startswith("matched") else set(b.index)
   eligible &= used
   for p in manifest["pairs"]:
    dd={};item={k:p[k] for k in ["name","role","outer","inner"]};item["branch"]=branch
    for side in ["train","valid"]:
     m=pd.read_csv(ROOT/p["files"][side+"_meta"]["path"],dtype={"group_hash":str})
     m=m[m.excel_row.isin(eligible)].copy()
     assert m.excel_row.is_unique
     x=b.loc[m.excel_row].reset_index(drop=True)
     m["clinical_y"]=m.y;m["y"]=x.y.to_numpy()
     dd[side]=x;dd[side+"_meta"]=m
     item[side+"_n"]=len(x);item[side+"_events"]=int(x.y.sum())
    assert not set(dd["train_meta"].group_hash)&set(dd["valid_meta"].group_hash)
    assert dd["train"].y.nunique()==2
    dest=lp/"pairs"/branch/(p["name"]+".joblib");dest.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(dd,dest,compress=3);pairs.append(item)
    if item["role"].startswith("development"):alljobs.append((line,branch,item))
   q=next(p for p in pairs if p["branch"]==branch and p["role"].startswith("heldout"))
   allcounts.append({"line":line,"branch":branch,"train_n":q["train_n"],"train_events":q["train_events"],"valid_n":q["valid_n"],"valid_events":q["valid_events"]})
  writej(lp/"fold_manifest.json",{"pairs":pairs,"original_manifest_sha256":sha(ROOT/"outputs"/oldstage/"fold_inputs/fold_manifest.json")})
 pd.DataFrame(allcounts).to_csv(OUT/"cohort_split_counts.csv",index=False)
 if "--boundaries-only" in sys.argv:
  writej(OUT/"BOUNDARY_QUALIFICATION.json",{"status":"PASS_corrected_POD1_observed_endpoint_and_all_rebuilt_split_boundaries","eligible_n":len(b),"eligible_events":int(b.y.sum()),"development_pairs":len(alljobs),"diagnostic_measurements_imputed":False,"model_fits_started":False})
  print("PASS corrected POD1 boundary qualification",len(b),int(b.y.sum()),len(alljobs));return
 # One stage-local pool; bounded by measured available memory and affinity.
 from concurrent.futures import ProcessPoolExecutor
 from multiprocessing import get_context
 available=next(int(v.split()[1])*1024 for v in Path("/proc/meminfo").read_text().splitlines() if v.startswith("MemAvailable:"))
 sys.path.insert(0,str(ROOT/"work/formal_development_20261018_v1"))
 from core import resource_snapshot
 actual=resource_snapshot();available=min(available,actual["available_bytes"])
 workers=min(len(alljobs),actual["effective_cpu"],max(1,int((available-proto["headroom_bytes"])//(450*1024**2))))
 with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
  for f in [pool.submit(cache_job,*job) for job in alljobs]:f.result()
 writej(OUT/"input_acceptance.json",{"status":"passed","source_sha256":sha(source),"eligible_n":len(b),"eligible_events":int(b.y.sum()),"predictor_bridge_receipt_sha256":sha(OUT/"PREDICTOR_SOURCE_BRIDGE.json"),"development_imputation_pairs":len(alljobs),"outcomes_enter_imputer":False,"observed_values_preserved":True,"heldout_cache_not_fit_before_lock":True,"POD23_or_clinical_label_in_predictors":False,"workers":workers,"complete_epoch":time.time()})
 print("POD1_INPUTS_READY",json.dumps(allcounts),flush=True)
if __name__=="__main__":main()

from pathlib import Path
import json,joblib,pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"outputs/pod1_update_20261017"
proto=json.loads((OUT/"protocol.json").read_text());records=[]
for line in ["geography","temporal"]:
 pairs=json.loads((OUT/line/"fold_manifest.json").read_text())["pairs"]
 for branch in proto["branches"]:
  final=joblib.load(OUT/line/"pairs"/branch/(line+".joblib"))
  tr=final["train_meta"];va=final["valid_meta"]
  assert not set(tr.excel_row)&set(va.excel_row)
  assert not set(tr.group_hash)&set(va.group_hash)
  if line=="geography":
   assert set(tr.center)<= {1,2,4} and set(va.center)<={3,5}
  else:
   assert (pd.to_datetime(tr.surgery_date,format="mixed")<pd.Timestamp("2022-01-01")).all()
   assert (pd.to_datetime(va.surgery_date,format="mixed")>=pd.Timestamp("2022-01-01")).all()
  all_outer=[]
  for outer in range(5):
   base=joblib.load(OUT/line/"pairs"/branch/(f"dev_fold_{outer}.joblib"))
   assert set(base["train_meta"].excel_row)|set(base["valid_meta"].excel_row)==set(tr.excel_row)
   all_outer.extend(base["valid_meta"].excel_row.tolist())
   innerparts=[]
   for inner in range(3):
    q=joblib.load(OUT/line/"pairs"/branch/f"dev_fold_{outer}"/(f"inner_{inner}.joblib"))
    assert set(q["train_meta"].excel_row)|set(q["valid_meta"].excel_row)==set(base["train_meta"].excel_row)
    assert not set(q["train_meta"].group_hash)&set(q["valid_meta"].group_hash)
    innerparts.extend(q["valid_meta"].excel_row.tolist())
   assert len(innerparts)==len(set(innerparts)) and set(innerparts)==set(base["train_meta"].excel_row)
  assert len(all_outer)==len(set(all_outer)) and set(all_outer)==set(tr.excel_row)
  records.append({"line":line,"branch":branch,"outer5_inner3_group_isolation":"passed","exact_development_coverage":"passed","original_holdout_and_cutoff":"passed","n_development":len(tr),"n_holdout":len(va)})
(OUT/"split_leakage_audit.json").write_text(json.dumps({"status":"passed","records":records},indent=2)+chr(10))
print("ALL10BRANCHLINE_SPLITS_VERIFIED")

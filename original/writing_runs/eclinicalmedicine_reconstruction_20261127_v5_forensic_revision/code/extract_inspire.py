"""INSPIRE-only stage comparison under an explicitly different feature contract."""
import csv
import hashlib
import json
from pathlib import Path
import runpy
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

here=Path(__file__).resolve().parents[1]
out=here/"private"
project=here.parents[1]
old=project/"outputs/public_eligibility_refinement_20261022_v1"
raw=Path("/rawdata/codex-workspaces/clinical-data-library/physionet/files/inspire/1.4.2")
digest=lambda f:hashlib.file_digest(f.open("rb"),"sha256").hexdigest()
seed=20261125
ORIGINAL_SHA='f3e18a42cfa6dbdf478a3e44b64b41b59b554abf0aaa67839e8b0c29e4423b96'
fields=["est_blood_loss","hes_ml","rbc_units","vasoactive_record"]
pre_labs=["wbc","alt","glucose"]
vital_codes={"ebl":fields[0],"hes":fields[1],"rbc":fields[2]}
vaso_codes={"dopai","epi","epii","nepi","pepi","phe","vaso","mlni"}
compact=["Age","Sex","PreopCr","PreopBUN","PreopAlb","PreopHb","diabetes_record","hypertension_record","cardiac_record"]
pre=compact+["height","weight","asa","rectal","colonic","preadmission_days",*pre_labs]
# Site is represented by two binary indicators for a single original categorical field.
end=pre+["duration_min","endoscopic",*fields]


def stream(table, selected, keys):
    dtypes={k:"int64" for k in keys}|{"chart_time":"int64","item_name":"string","value":"float64"}
    for chunk in pd.read_csv(raw/table,dtype=dtypes,usecols=list(dtypes),chunksize=400000):
        filt=chunk[keys[0]].isin(selected.index)&chunk.item_name.isin(selected.columns_to_use)
        if filt.any():
            yield chunk.loc[filt].merge(selected.clocks,how="inner",left_on=keys[0],right_index=True,validate="many_to_one")


def main():
    hashes={}
    official={name:h for h,name in (s.split() for s in (raw/"SHA256SUMS.txt").read_text().splitlines())}
    for name in ["labs.csv.gz","vitals.csv.gz","operations.csv.gz","parameters.csv","schema.csv"]:
        hashes[name]=digest(raw/name)
        assert hashes[name]==official[name]
    m=pd.read_csv(old/"PRIVATE_COMMON6_METADATA.csv").set_index("record_key",verify_integrity=True)
    x=pd.read_csv(old/"PRIVATE_COMMON6_FEATURES.csv").set_index("record_key",verify_integrity=True)
    m=m.loc[x.index]
    assert len(m)==6043 and m.y_scr.sum()==253 and m.subject_id.is_unique and m.op_id.is_unique
    assert x.group_hash.is_unique
    p=pd.read_csv(old/"PRIVATE_FIRST_OPERATION_PROFILE.csv").set_index("op_id",verify_integrity=True).loc[m.op_id]
    assert np.array_equal(p.subject_id,m.subject_id)
    assert p.opstart_time.notna().all() and p.opend_time.notna().all() and (p.opend_time>p.opstart_time).all()
    x["Sex"]=x.Sex.map({"0":0,"1":1,"F":0,"M":1,0:0,1:1})
    assert x.Sex.notna().all() and set(x.Sex)=={0,1}
    for name,columns in {"diabetes_record":["prior_coded_diabetes"],"hypertension_record":["prior_coded_hypertension"],
                         "cardiac_record":["prior_coded_ischemic_heart_disease","prior_coded_heart_failure"]}.items():
        assert all(set(p[c].dropna().unique())<={0,1,True,False} for c in columns)
        x[name]=p[columns].fillna(0).astype(int).max(axis=1).to_numpy()
    for c in ["height","weight","asa"]:
        x[c]=pd.to_numeric(p[c],errors="coerce").to_numpy()
    nonpositive=(x[["height","weight","asa"]]<=0).sum().to_dict()
    x[["height","weight","asa"]]=x[["height","weight","asa"]].where(x[["height","weight","asa"]]>0)
    assert set(p.organ)=={"gastric","colorectal"}
    # Use the accepted organ classification; split colorectal codes into rectal and other.
    pcode=p.pcs.astype(str)
    assert pcode.str.len().ge(5).all()
    colorectal=p.organ.eq("colorectal")
    rectal=colorectal & pcode.str[3].eq("P")
    colonic=colorectal & ~rectal
    assert np.array_equal((rectal|colonic).to_numpy(),colorectal.to_numpy())
    x["rectal"]=rectal.astype(int).to_numpy()
    x["colonic"]=colonic.astype(int).to_numpy()
    x["preadmission_days"]=((p.opstart_time-p.admission_time)/1440).where(p.opstart_time>=p.admission_time).to_numpy()
    x["duration_min"]=(p.opend_time-p.opstart_time).to_numpy()
    assert set(pcode.str[4])=={"0","4"}
    x["endoscopic"]=pcode.str[4].eq("4").astype(int).to_numpy()

    class Select:
        def __init__(self, clocks, names):
            self.clocks=clocks
            self.index=clocks.index
            self.columns_to_use=names
    clock=p.reset_index().set_index("subject_id")[["opstart_time"]]
    labparts=[]
    for v in stream("labs.csv.gz",Select(clock,pre_labs),["subject_id"]):
        delta=v.opstart_time-v.chart_time
        good=delta.gt(0)&delta.le(30*1440)&np.isfinite(v.value)&v.value.gt(0)
        labparts.append(v.loc[good,["subject_id","item_name","chart_time","value"]])
    a=pd.concat(labparts,ignore_index=True)
    grp=["subject_id","item_name"]
    latest=a.loc[a.chart_time.eq(a.groupby(grp).chart_time.transform("max"))]
    ll=latest.groupby(grp).value.agg(["min","max"])
    conflicts=int(ll["min"].ne(ll["max"]).sum())
    labs=ll["min"].where(ll["min"].eq(ll["max"])).unstack().reindex(m.subject_id)
    x[pre_labs]=labs[pre_labs].to_numpy()

    # Qualify charted availability with an in-window heart rate track, while
    # preserving missing quantities when their item is absent.
    vitparts=[]
    for v in stream("vitals.csv.gz",Select(p[["opstart_time","opend_time"]],set(vital_codes)|vaso_codes|{"hr"}),["op_id"]):
        good=v.chart_time.ge(v.opstart_time)&v.chart_time.le(v.opend_time)&v.value.ge(0)&np.isfinite(v.value)
        vitparts.append(v.loc[good].groupby(["op_id","item_name"]).value.max())
    q=pd.concat(vitparts).groupby(level=[0,1]).max().unstack().reindex(m.op_id)
    for k,name in vital_codes.items():
        x[name]=q[k].to_numpy()
    vaso=q.reindex(columns=sorted(vaso_codes)).gt(0).any(axis=1)
    assert vaso.any()
    x["vasoactive_record"]=vaso.astype(float).where(vaso|q.hr.gt(0)).to_numpy()
    assert x[end].shape[1]==24 and x[end].notna().any().all()
    print("Prepared accepted cohort",len(x),int(m.y_scr.sum()),flush=True)
    columns = {"compact9":compact, "expanded17":pre, "operation_end23":end}
    x = x[end].copy()
    x["organ"] = p.organ.to_numpy()
    x["subject_id"] = m.subject_id.to_numpy()
    x["op_id"] = m.op_id.to_numpy()
    x["y"] = m.y_scr.to_numpy()
    x["stage"] = m.stage_scr.to_numpy()
    x["group_hash"] = m.subject_id.astype(str).to_numpy()
    x.to_csv(out/"INSPIRE_COHORT.csv")
    (here/"qa/INSPIRE_EXTRACTION.json").write_text(json.dumps(
        {"derived_from_frozen_extractor_sha256":ORIGINAL_SHA,
         "source_files":hashes,"cohort":len(x),"events":int(x.y.sum()),
         "columns":columns,"feature_observed_n":x[end].notna().sum().to_dict()},indent=2)+"\n")

if __name__=="__main__":
    main()

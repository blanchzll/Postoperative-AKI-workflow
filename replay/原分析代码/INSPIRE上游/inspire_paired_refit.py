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
out=here/"external/inspire_paired_refit"
project=here.parents[2]
old=project/"outputs/public_eligibility_refinement_20261022_v1"
raw=Path("/rawdata/codex-workspaces/clinical-data-library/physionet/files/inspire/1.4.2")
digest=lambda f:hashlib.file_digest(f.open("rb"),"sha256").hexdigest()
seed=20261125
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
    y=m.y_scr.to_numpy(dtype=int)
    train,test=train_test_split(np.arange(len(x)),test_size=.4,random_state=seed,stratify=y)
    test=test[np.argsort(m.op_id.to_numpy()[test],kind="stable")]
    assert len(set(train)&set(test))==0 and len(train)+len(test)==len(x)
    scores={}
    labels=y[test]
    for name,cols in {"compact9":compact,"expanded17":pre,"operation_end23":end}.items():
        pipe=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),
                           LogisticRegression(C=1,max_iter=1000,random_state=seed))
        pipe.fit(x.iloc[train][cols],y[train])
        assert pipe["logisticregression"].n_iter_.max()<1000
        scores[name]=pipe.predict_proba(x.iloc[test][cols])[:,1]
    orders={name:np.argsort(-s,kind="stable") for name,s in scores.items()}
    aggs=runpy.run_path(str(project/"writing_runs/paired_capacity_grid_20261121/code/analyze.py"))
    rng=np.random.default_rng(seed)
    counts=np.vstack([np.ones(len(test),dtype=int),rng.multinomial(len(test),np.ones(len(test))/len(test),size=2000)])
    compare=[("expanded17","compact9"),("operation_end23","expanded17"),("operation_end23","compact9")]
    data=[]
    def inside(order,k,w):
        weights=w[order]
        kept=np.minimum(np.maximum(0,k-(np.cumsum(weights)-weights)),weights)
        final=np.empty_like(w)
        final[order]=kept
        return final
    for cap in (10,20,30):
        k=(cap*len(test)+99)//100
        for name,ref in compare:
            draws={}
            for mode in (["fixed","same_yield"] if cap==20 else ["fixed"]):
                measures=[]
                for w in counts:
                    a=inside(orders[ref],k,w)
                    target=int(a@labels)
                    j=k if mode=="fixed" else aggs["minimum_for_target"](labels,orders[name],w,target)
                    b=inside(orders[name],j,w)
                    entrants=np.maximum(b-a,0); exited=np.maximum(a-b,0)
                    assert entrants.sum()-exited.sum()==j-k
                    assert int(entrants@labels)-int(exited@labels)==int(b@labels)-target
                    if mode=="same_yield": assert int(b@labels)==target
                    measures.append((k,j,target,int(b@labels),int(b@labels)-target,j-k,
                        entrants.sum(),exited.sum(),entrants@labels,exited@labels))
                values=np.array(measures)
                low,high=np.quantile(values[1:],[.025,.975],axis=0)
                for i,field in enumerate(("reference_list","comparison_list","reference_events","comparison_events","event_difference",
                     "list_length_difference","entered","left","entered_with_AKI","left_with_AKI")):
                    data.append([cap,mode,name,ref,field,int(values[0,i]),low[i],high[i]])
    pd.DataFrame(data,columns=["capacity_pct","rule","comparison","reference","metric","point","lower95","upper95"]).to_csv(out/"PAIRED_RESULTS.csv",index=False)
    metadata={"status":"PASS_exploratory_INSPIRE_refit","external_original_models_scored":0,
       "protocol_sha256":digest(out/"PROTOCOL.md"),"source_sha256":hashes,
       "accepted_inputs_sha256":{name:digest(old/name) for name in ("PRIVATE_COMMON6_FEATURES.csv","PRIVATE_COMMON6_METADATA.csv","PRIVATE_FIRST_OPERATION_PROFILE.csv")},
       "cohort":len(x),"events":int(y.sum()),"train":len(train),"train_events":int(y[train].sum()),
       "test":len(test),"test_events":int(labels.sum()),"bootstrap":2000,"seed":seed,
       "columns":{"compact9":compact,"expanded17":pre,"operation_end23":end},
       "observed_by_field":x[end].notna().sum().to_dict(),"preop_latest_lab_conflicts":conflicts,
       "nonpositive_demographic_values":nonpositive,"vitaldb_linker_nonmissing_in_this_target":int(p.case_id.notna().sum()),
       "metrics":{key:{"AUROC":roc_auc_score(labels,s),"AP":average_precision_score(labels,s)} for key,s in scores.items()}}
    (out/"VERIFICATION.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print("SUCCESS",metadata["test"],metadata["test_events"],flush=True)


if __name__=="__main__":
    main()

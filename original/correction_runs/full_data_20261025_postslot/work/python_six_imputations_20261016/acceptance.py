"""Meaningful donor, category, observed-cell and training/validation boundary checks."""
from pathlib import Path
import json,copy,tempfile,shutil,importlib.util
import numpy as np,pandas as pd,joblib
from donor_helpers import pmm_donors,mixed_knn_transform
from mixed_imputer import MixedImputer,METHODS
from run_imputation_jobs import BASE,ROOT,atomic,sha
def main():
    rejected=[]
    draft=(Path(__file__).parent/"local_helpers_draft.py").read_text().strip()
    if draft.startswith(chr(96)*3):draft="\n".join(draft.splitlines()[1:-1])
    scope={};exec(compile(draft,"local_draft","exec"),scope)
    try:
        v=scope["pmm_donors"](np.array([0.,10.]),np.array([9.]),np.array([100.,200.]),1,np.random.default_rng(42))
        assert v.shape==(1,) and v[0]==200.
    except Exception as e:rejected.append({"function":"pmm_donors","failure":repr(e)})
    try:
        a=np.array([[1.,0.],[2.,1.],[3.,0.]])
        q=np.array([[99.,np.nan]])
        result=scope["mixed_knn_transform"](a,a,q,[0],[1],1)
        assert result[0,0]==99.,"Observed cell changed"
    except Exception as e:rejected.append({"function":"mixed_knn_transform","failure":repr(e)})
    assert len(rejected)==2
    a=np.array([0.,10.]);b=np.array([100.,200.])
    assert pmm_donors(a,np.array([9.]),b,1,np.random.default_rng(1))[0]==200
    assert len(pmm_donors(a,np.array([]),b,3,np.random.default_rng(1)))==0
    tie=pmm_donors(np.zeros(100),np.zeros(100),np.arange(100.),5,np.random.default_rng(2))
    assert np.max(tie)>5 and set(tie)<=set(np.arange(100.))
    for bad in [np.array([np.nan]),np.array([np.inf])]:
        try:pmm_donors(a,bad,b,1,np.random.default_rng(1))
        except ValueError:pass
        else:raise AssertionError("Nonfinite PMM prediction accepted")
    train=np.array([[0.,10.,0.],[1.,20.,1.],[2.,30.,0.]])
    q=np.array([[1.,np.nan,1.],[np.nan,30.,0.],[np.nan,np.nan,np.nan]])
    expected=q.copy();out=mixed_knn_transform(train,train,q,[0,1],[2],1)
    observed=np.isfinite(q);assert np.array_equal(out[observed],q[observed]) and np.isnan(q[~observed]).all()
    assert np.allclose(out[[2,0,1]],mixed_knn_transform(train,train,q[[2,0,1]],[0,1],[2],1))
    assert set(out[:,2])<=set(train[:,2]) and np.isfinite(out).all()
    rng=np.random.default_rng(55);n=90
    frame=pd.DataFrame({"Age":rng.uniform(30,80,n),"Lab":rng.uniform(1,8,n),"WeightLoss":rng.normal(0,3,n),"Empty":np.nan,"Sex":rng.choice(["0","1"],n),"ASA":rng.choice(["1","2","3"],n)})
    for c in ["Age","Lab","WeightLoss","Sex","ASA"]:
        frame.loc[rng.choice(n,12,replace=False),c]=np.nan
    spec={"num":["Age","Lab","WeightLoss","Empty"],"cat":["Sex","ASA"],"cat_levels":{"Sex":["0","1"],"ASA":["1","2","3"]}}
    query=frame.iloc[:12].copy();query.loc[query.index[0],"Empty"]=123.
    records=[]
    for method in METHODS:
        original=frame.copy(deep=True);before=query.copy(deep=True)
        m=MixedImputer(spec,method,seed=42,iterations=2,trees=8,neighbors=5,threads=2)
        filled=m.fit_transform(frame);snapshot=m.train_filled_.copy();valid=m.transform(query)
        altered=query.copy();altered.loc[:,"Lab"]=9999.
        m.transform(altered);again=m.transform(query)
        assert np.array_equal(snapshot,m.train_filled_)
        assert valid.equals(again) and frame.equals(original) and query.equals(before)
        assert not filled.isna().any().any() and not valid.isna().any().any()
        for x,y in [(frame,filled),(query,valid)]:
            for c in x:
                mask=x[c].notna()
                if c in spec["cat"]:
                    assert np.array_equal(x.loc[mask,c].astype(str),y.loc[mask,c].astype(str))
                    assert set(y[c])<=set(spec["cat_levels"][c])
                else:assert np.allclose(x.loc[mask,c],y.loc[mask,c])
        assert (filled[["Age","Lab","Empty"]].to_numpy()>=0).all()
        assert filled.WeightLoss.lt(0).any()
        if method=="mean_mode":
            assert np.allclose(filled.loc[frame.Age.isna(),"Age"],frame.Age.mean())
            assert filled.loc[frame.Sex.isna(),"Sex"].eq(frame.Sex.mode().iloc[0]).all()
        if method=="pmm":
            for c in ["Age","Lab","WeightLoss"]:
                assert set(filled.loc[frame[c].isna(),c])<=set(frame[c].dropna())
                assert set(valid.loc[query[c].isna(),c])<=set(frame[c].dropna())
        d=Path(tempfile.mkdtemp(prefix="python_imputer_acceptance_",dir=ROOT/"tmp"))
        joblib.dump(m,d/"state.joblib")
        assert joblib.load(d/"state.joblib").transform(query).equals(valid)
        shutil.rmtree(d)
        records.append({"method":method,"passed":True,"observed_values_preserved":True,"categories_valid":True,"validation_does_not_change_training_state":True,"serialization_verified":True})
    receipt={"status":"passed","synthetic_engineering_checks_only":True,"methods":records,"true_PMM_donor_membership_verified":True,"random_boundary_ties_verified":True,"mean_mode_separate_numeric_and_categorical_verified":True,"KNN_query_order_invariance_verified":True,"local_draft_rejected":rejected,"critical_helpers_authorship":"Codex correction after failed local-model draft; not counted as local functional success."}
    atomic(BASE/"functional_acceptance.json",receipt);print(json.dumps(receipt))
if __name__=="__main__":main()


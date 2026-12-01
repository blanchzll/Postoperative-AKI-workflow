"""Reproduce local 9/17/23-input INSPIRE fits and operation lists from the authorised analytical table."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

BASE=Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inspire_table",type=Path)
    args=p.parse_args()
    x=pd.read_csv(args.inspire_table,dtype={"record_key":str,"group_hash":str})
    assert x.group_hash.is_unique and x.op_id.is_unique and len(x)==6043
    feature_sets=json.loads((BASE/"规则"/"INSPIRE_EXTRACTION.json").read_text())["columns"]
    train,test=train_test_split(np.arange(len(x)),test_size=.4,random_state=20261125,stratify=x.y)
    test=test[np.argsort(x.op_id.to_numpy()[test],kind="stable")]
    a,b=x.iloc[train],x.iloc[test].reset_index(drop=True)
    assert len(a)==3625 and len(b)==2418 and a.y.sum()==152 and b.y.sum()==101
    rankings={}
    cap=(len(b)+4)//5
    for name,features in feature_sets.items():
        fit=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),
                          LogisticRegression(C=1,max_iter=2000,random_state=20261126))
        fit.fit(a[features],a.y)
        score=fit.predict_proba(b[features])[:,1]
        rankings[name]=np.lexsort((b.op_id.to_numpy(),b.group_hash.to_numpy(),-score))
    counts={k:int(b.y.iloc[ix[:cap]].sum()) for k,ix in rankings.items()}
    assert counts=={"compact9":48,"expanded17":53,"operation_end23":59}
    pre,end=rankings["expanded17"],rankings["operation_end23"]
    union=np.union1d(pre[:cap],end[:cap])
    equal=[len(union),int(b.y.iloc[pre[:len(union)]].sum()),int(b.y.iloc[union].sum())]
    assert equal==[624,62,66]
    print(json.dumps({"20_percent_places":cap,"observed_cases":counts,"matched_total":equal}))

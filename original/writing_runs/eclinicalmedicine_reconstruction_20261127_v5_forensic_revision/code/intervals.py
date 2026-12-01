"""Uncertainty for held-out model metrics and explicit update parameters."""
from pathlib import Path
import json
import os
from joblib import Parallel,delayed
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

from evaluate import R,RUN,load_target,weights,solve

def perf_w(y,p,w):
    n=w.sum(); e=w@y
    simple=[w@((y-p)**2)/n, e/(w@p)]
    foo=logit(np.clip(p,1e-8,1-1e-8))
    one=np.ones(len(y))
    if 0<e<n:
        mask=w>0
        simple.extend([roc_auc_score(y[mask],p[mask],sample_weight=w[mask]),
                       average_precision_score(y[mask],p[mask],sample_weight=w[mask]),
                       solve(one[:,None],y,w,fixed=foo)[0],solve(np.c_[one,foo],y,w)[1]])
    else:
        simple.extend([np.nan]*4)
    return simple

def interval(tags,frame,p,w):
    y=frame.y.to_numpy(dtype=int)
    stack=np.array([perf_w(y,p,ww) for ww in w])
    rows=[]
    for i,name in enumerate(['brier','oe','auroc','auprc','citl','slope']):
        ok=np.isfinite(stack[1:,i])
        a,b=np.quantile(stack[1:,i][ok],[.025,.975]) if ok.any() else (np.nan,np.nan)
        rows.append(dict(**tags,metric=name,point=stack[0,i],lower95=a,upper95=b,valid=int(ok.sum())))
    return rows

def jobs():
    df=pd.read_csv(RUN/'private/IECV_PREDICTIONS.csv')
    for cohort,f in df.loc[df.model.eq('ridge')].groupby('cohort'):
        f=f.reset_index(drop=True)
        w=weights(f)
        for feat in [c for c in ['p9','p27','p38'] if f[c].notna().all()]:
            yield dict(source='China',cohort=cohort,feature=feat,view='ridge_heldout'),f,f[feat].to_numpy(),w
    f,original,_=load_target()
    train,test=train_test_split(np.arange(len(f)),test_size=.4,random_state=20261125,stratify=f.y)
    test=test[np.argsort(f.op_id.to_numpy()[test],kind='stable')]
    a,b=f.iloc[train],f.iloc[test].copy()
    w=weights(b)
    assert len(a)==3625 and len(b)==2418
    coeff=[]
    for line,p in original.items():
        l=logit(np.clip(p,1e-8,1-1e-8))
        z=l[train]
        unity=np.ones((len(a),1))
        ia=solve(unity,a.y.to_numpy(),fixed=z)[0]
        j,s=solve(np.c_[unity,z],a.y.to_numpy())
        coeff.append(dict(line=line,intercept_only=ia,intercept_joint=j,slope_joint=s,adaptation_n=len(a),adaptation_events=int(a.y.sum())))
        for version,pv in [('source_calibrated',p[test]),('local_intercept',expit(l[test]+ia)),
                           ('local_intercept_slope',expit(j+s*l[test]))]:
            yield dict(source='INSPIRE',cohort='heldout',feature=line,view=version),b,pv,w
    pd.DataFrame(coeff).to_csv(R/'INSPIRE_UPDATE_COEFFICIENTS.csv',index=False)
    cols=json.loads((RUN/'qa/INSPIRE_EXTRACTION.json').read_text())['columns']
    for feature,fields in cols.items():
        model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),
                            LogisticRegression(C=1,max_iter=2000))
        model.fit(a[fields],a.y)
        yield dict(source='INSPIRE',cohort='heldout',feature=feature,view='local_refit'),b,model.predict_proba(b[fields])[:,1],w

def main():
    current=list(jobs())
    out=Parallel(n_jobs=min(len(os.sched_getaffinity(0)),len(current)))(delayed(interval)(*j) for j in current)
    pd.DataFrame([row for rows in out for row in rows]).to_csv(R/'PERFORMANCE_INTERVALS.csv',index=False)
    print('Performance intervals complete.',flush=True)

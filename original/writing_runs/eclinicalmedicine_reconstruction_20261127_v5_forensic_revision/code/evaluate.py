"""Paired policy evaluation and calibration on held-out operation-level predictions."""
from pathlib import Path
import json
import os

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from iecv import ROOT, RUN, SEED, digest

R = RUN/'results'
B = 2000
CAP = np.arange(5,31)
THRESHOLDS = np.arange(2,21)/100
T = ROOT/'correction_runs/full_data_20261025_postslot/outputs/translation_extension_20261031_v2'

def weights(frame):
    """Fixed centers; resample clusters with replacement within center."""
    rng = np.random.default_rng(SEED)
    w = np.ones((B+1,len(frame)),dtype=np.int16)
    assert frame.groupby('group_hash').center.nunique().max()==1
    for h in frame.center.unique():
        ii = np.flatnonzero(frame.center.eq(h))
        key, groups = np.unique(frame.group_hash.to_numpy()[ii],return_inverse=True)
        w[1:,ii] = rng.multinomial(len(key),np.full(len(key),1/len(key)),size=B)[:,groups]
    return w

def div(x, y):
    return float(x/y) if y>0 else np.nan

def ordered(frame, p):
    return np.lexsort((frame.sort_key.to_numpy(), frame.group_hash.to_numpy(), -p))

def capture(frame, p, w, caps=CAP):
    all_n=np.zeros((len(w),len(caps)),dtype=int)
    all_y=np.zeros_like(all_n)
    y=frame.y.to_numpy()
    for h in frame.center.unique():
        ii=np.flatnonzero(frame.center.eq(h))
        local=frame.iloc[ii]
        order=ii[ordered(local,p[ii])]
        W=w[:,order]
        c=np.cumsum(W, axis=1)
        a=c-W
        k=(caps[None,:]*c[:,-1,None]+99)//100
        all_n+=k
        for j in range(len(caps)):
            all_y[:,j]+=np.clip(k[:,j,None]-a,0,W)@y[order]
    return all_n,all_y

def capture_table(frame, predictions):
    w=weights(frame)
    n=w.sum(axis=1)
    out=[]
    results={k:capture(frame,p,w) for k,p in predictions.items()}
    pairs=list(zip(list(predictions)[:-1],list(predictions)[1:]))
    standardized=[]
    working=[]
    for ref,alt in pairs:
        rr=results[ref][1]; aa=results[alt][1]
        scores=1000*(aa-rr)/n[:,None]
        sd=scores[1:].std(axis=0,ddof=1)
        z=np.divide(scores[1:]-scores[0],sd,out=np.zeros_like(scores[1:]),where=sd>0)
        standardized.append(abs(z))
        working.append((ref,alt,scores,sd))
    cutoff=float(np.quantile(np.column_stack(standardized).max(axis=1),.95))
    for ref,alt,scores,sd in working:
        lo,hi=np.quantile(scores[1:],[.025,.975],axis=0)
        for j,c in enumerate(CAP):
            out.append(dict(ref=ref,alt=alt,cap=int(c),ref_y=int(results[ref][1][0,j]),
                            alt_y=int(results[alt][1][0,j]),k=int(results[ref][0][0,j]),
                            difference=float(scores[0,j]),point_low=float(lo[j]),point_high=float(hi[j]),
                            simultaneous_low=float(scores[0,j]-cutoff*sd[j]),
                            simultaneous_high=float(scores[0,j]+cutoff*sd[j]),critical=cutoff))
    return out,w

def solve(z,y,w=None,fixed=None,penalty=0.):
    w=np.ones(len(y)) if w is None else w.astype(float)
    off=np.zeros(len(y)) if fixed is None else fixed
    if w@y<=0 or w@(1-y)<=0:
        return np.full(z.shape[1],np.nan)
    b=np.zeros(z.shape[1])
    reg=np.diag(np.r_[1e-9,np.repeat(penalty+1e-9,z.shape[1]-1)])
    for _ in range(36):
        pp=expit(z@b+off)
        grad=z.T@(w*(y-pp))-reg@b
        hess=(z.T*(w*pp*(1-pp)))@z+reg
        step=np.linalg.solve(hess,grad)
        scale=max(1,float(np.max(abs(step)))/2)
        b+=step/scale
        if np.linalg.norm(step)<2e-7:
            return b
    return np.full(z.shape[1],np.nan)

def perf(y,p):
    l=logit(np.clip(p,1e-8,1-1e-8))
    unity=np.ones((len(y),1))
    if len(np.unique(y))==2:
        d=dict(auroc=roc_auc_score(y,p),auprc=average_precision_score(y,p),
               citl=solve(unity,y,fixed=l)[0],slope=solve(np.c_[unity,l],y)[1])
    else:
        d=dict(auroc=np.nan,auprc=np.nan,citl=np.nan,slope=np.nan)
    return dict(n=len(y),events=int(y.sum()),brier=np.mean((y-p)**2),oe=div(y.sum(),p.sum()),**d)

def mask20(frame,p):
    sel=np.zeros(len(frame),dtype=bool)
    for h in frame.center.unique():
        ii=np.flatnonzero(frame.center.eq(h))
        ix=ii[ordered(frame.iloc[ii],p[ii])[:(len(ii)+4)//5]]
        sel[ix]=True
    return sel

def decision(y,selection):
    t=int(np.sum(y[selection]))
    k=int(sum(selection))
    return dict(k=k,tp=t,fp=k-t,sensitivity=div(t,int(y.sum())),ppv=div(t,k),nne=div(k,t),
                population_risk=float(np.mean(y)),lift=div(div(t,k),float(np.mean(y))))

def dca(y, p, named):
    rows=[]
    names={**named,'assess_all':np.ones(len(y),bool),'assess_none':np.zeros(len(y),bool)}
    for cut in THRESHOLDS:
        for policy,sel in {**names,'probability_threshold':p>=cut}.items():
            assert len(sel)==len(y)
            info=decision(y,sel)
            nb=(info['tp']-info['fp']*cut/(1-cut))/len(y)
            rows.append(dict(threshold=cut,policy=policy,nb=nb,**info))
    return rows

def calibration(y,p,w):
    l=logit(np.clip(p,1e-8,1-1e-8))
    lo,hi=np.quantile(l,[.02,.98])
    if hi<=lo or len(np.unique(l))<6:
        return []
    knots=np.unique(np.quantile(l,[0,.25,.5,.75,1]))
    spline=SplineTransformer(degree=3,knots=knots[:,None],include_bias=False,
                             extrapolation='linear')
    z=np.c_[np.ones(len(l)),spline.fit_transform(l[:,None])]
    q=np.linspace(lo,hi,100)
    test=np.c_[np.ones(len(q)),spline.transform(q[:,None])]
    draws=np.array([expit(test@solve(z,y,ww,penalty=.25)) for ww in w[:501]])
    valid=np.isfinite(draws[1:]).all(axis=1)
    assert valid.sum()>475
    low,high=np.quantile(draws[1:][valid],[.025,.975],axis=0)
    return [dict(predicted=expit(lg),observed=mean,lower95=a,upper95=b,valid_draws=int(valid.sum()))
            for lg,mean,a,b in zip(q,draws[0],low,high)]

def equal_and_entering(frame,pref,palt):
    y=frame.y.to_numpy()
    stage=np.asarray(frame.stage.ge(2),dtype=int)
    by=[]
    for h in frame.center.unique():
        ii=np.flatnonzero(frame.center.eq(h))
        local=frame.iloc[ii]
        first=ii[ordered(local,pref[ii])]
        second=ii[ordered(local,palt[ii])]
        k=(len(ii)+4)//5
        a=first[:k]
        target=y[a].sum()
        j=int(np.searchsorted(np.cumsum(y[second]),target)+1) if target>0 else 0
        for name,b in [('fixed',second[:k]),('equal_yield',second[:j])]:
            enter=np.setdiff1d(b,a)
            leave=np.setdiff1d(a,b)
            assert y[enter].sum()-y[leave].sum()==y[b].sum()-target
            if name=='equal_yield': assert y[b].sum()==target
            by.append(dict(center=h,rule=name,ref_k=k,alt_k=len(b),ref_y=int(target),alt_y=int(y[b].sum()),
                           new_n=len(enter),left_n=len(leave),new_y=int(y[enter].sum()),
                           left_y=int(y[leave].sum()),new_stage23=int(stage[enter].sum()),ref_stage23=int(stage[a].sum())))
    return by

def run_china(key, frame):
    cohort, family=key
    frame=frame.sort_values('excel_row').assign(sort_key=lambda x:x.excel_row).reset_index(drop=True)
    ps={c:frame[c].to_numpy() for c in ['p9','p27','p38'] if frame[c].notna().all()}
    cap,w=capture_table(frame,ps)
    tags=dict(cohort=cohort,model=family)
    metrics=[];curves=[];net=[];handover=[]
    age=pd.Series(np.where(frame.Age.isna(),'missing',np.where(frame.Age.lt(65),'<65','65+')))
    subgroups={'center':frame.center,'sex':frame.Sex,'age':age,'tumor_group':frame.TumorGroup}
    for name,p in ps.items():
        selected=mask20(frame,p)
        y=frame.y.to_numpy()
        info=decision(y,selected)
        metrics.append(dict(**tags,feature=name,group='overall',level='all',**perf(y,p),**info,
                            severe_tp=int((frame.stage.ge(2)&selected).sum()),
                            severe_n=int(frame.stage.ge(2).sum())))
        for field,g in subgroups.items():
            for level,ids in g.fillna('missing').groupby(g.fillna('missing')).groups.items():
                pair=y[ids]
                metrics.append(dict(**tags,feature=name,group=field,level=level,
                                    **perf(pair,p[ids]),**decision(pair,selected[ids]),
                                    severe_tp=int((frame.stage.iloc[ids].ge(2)&selected[ids]).sum()),
                                    severe_n=int(frame.stage.iloc[ids].ge(2).sum())))
        if family=='ridge':
            net.extend(dict(**tags,feature=name,**r) for r in dca(y,p,{'capacity20':selected}))
            curves.extend(dict(**tags,feature=name,**r) for r in calibration(y,p,w))
    for ref,alt in zip(list(ps)[:-1],list(ps)[1:]):
        handover.extend(dict(**tags,ref=ref,alt=alt,**r)
                        for r in equal_and_entering(frame,ps[ref],ps[alt]))
    return ([dict(**tags,**r) for r in cap],metrics,curves,net,handover)

def load_target():
    raw=pd.read_csv(RUN/'private/INSPIRE_COHORT.csv',dtype={'record_key':str,'group_hash':str}).set_index('record_key')
    assert len(raw)==6043 and raw.y.sum()==253 and raw.group_hash.is_unique and raw.op_id.is_unique
    data={}
    limits={}
    lock=json.loads((T/'PRE_SCORE_LOCK.json').read_text())
    for item in lock['source_models']:
        model=Path(item['model_lock'])
        assert digest(model)==item['model_lock_sha256']
        line=item['line']
        status=json.loads((T/line/'PREDICTION_ACCEPTANCE.json').read_text())
        path=T/line/'PRIVATE_PREDICTIONS.csv'
        assert digest(path)==status['prediction_sha256']
        frame=pd.read_csv(path,dtype={'record_key':str}).set_index('record_key').loc[raw.index]
        assert np.array_equal(frame.y_scr,raw.y)
        data[line]=frame.prob_calibrated.to_numpy()
        limits[line]=json.loads(model.read_text())['training_thresholds']['training_sensitivity80']
    raw['center']='INSPIRE'
    raw['sort_key']=raw.op_id
    offsets=[]
    for line,p in data.items():
        y=raw.y.to_numpy()
        for rule,sel in [('source_sensitivity80',p>=limits[line]), ('capacity20',mask20(raw,p))]:
            offsets.append(dict(line=line,rule=rule,n=len(raw),events=int(y.sum()),**decision(y,sel)))
    totals=pd.DataFrame(offsets)
    assert totals.k.tolist() in [[3910,1209,2849,1209],[2849,1209,3910,1209]],totals
    totals.to_csv(R/'INSPIRE_FROZEN_POLICY_6043.csv',index=False)
    return raw,data,limits

def run_target():
    raw,data,limits=load_target()
    train,test=train_test_split(np.arange(len(raw)),test_size=.4,random_state=20261125,stratify=raw.y)
    test=test[np.argsort(raw.op_id.to_numpy()[test],kind='stable')]
    a,b=raw.iloc[train],raw.iloc[test].reset_index(drop=True)
    assert set(a.group_hash).isdisjoint(b.group_hash)
    y=b.y.to_numpy();ya=a.y.to_numpy()
    d=json.loads((RUN/'qa/INSPIRE_EXTRACTION.json').read_text())['columns']
    local={}
    for name,features in d.items():
        pipe=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),
                           LogisticRegression(C=1,max_iter=2000,random_state=SEED))
        pipe.fit(a[features],a.y)
        local[name]=pipe.predict_proba(b[features])[:,1]
    cap,w=capture_table(b,local)
    offsets=[]; metrics=[];curves=[];net=[];handover=[]
    for ref,alt in zip(list(local)[:-1],list(local)[1:]):
        handover.extend(dict(ref=ref,alt=alt,**r) for r in equal_and_entering(b,local[ref],local[alt]))
    for name,p in local.items():
        offsets.append((name,'local_refit',p,{}))
    for line,p in data.items():
        lg=logit(np.clip(p,1e-8,1-1e-8))
        l,r=lg[train],lg[test]
        c=solve(np.ones((len(l),1)),ya,fixed=l)[0]
        cf=solve(np.c_[np.ones(len(l)),l],ya)
        assert np.isfinite(c) and np.isfinite(cf).all()
        offsets.extend([(line,'source_calibrated',p[test],{'source_sensitivity80':p[test]>=limits[line]}),
                        (line,'local_intercept',expit(r+c),{}),
                        (line,'local_intercept_slope',expit(cf[0]+cf[1]*r),{})])
    for name,view,p,extra in offsets:
        ms=mask20(b,p)
        assert ms.sum()==(len(b)+4)//5
        tag=dict(feature=name,view=view)
        metrics.append(dict(**tag,group='overall',level='all',**perf(y,p),**decision(y,ms),
                            severe_n=int(b.stage.ge(2).sum()),severe_tp=int((b.stage.ge(2)&ms).sum())))
        subgroups={'sex':b.Sex,'age':pd.Series(np.where(b.Age.lt(65),'<65','65+')),'organ':b.organ}
        for g,x in subgroups.items():
            for level,ids in x.groupby(x).groups.items():
                metrics.append(dict(**tag,group=g,level=level,**perf(y[ids],p[ids]),**decision(y[ids],ms[ids]),
                                    severe_n=int(b.stage.iloc[ids].ge(2).sum()),
                                    severe_tp=int((b.stage.iloc[ids].ge(2)&ms[ids]).sum())))
        curves+= [dict(**tag,**r) for r in calibration(y,p,w)]
        net+= [dict(**tag,**r) for r in dca(y,p,{'capacity20':ms,**extra})]
    for name,vals in [('CAPACITY',cap),('METRICS',metrics),('CALIBRATION',curves),('DCA',net),('HANDOVER',handover)]:
        pd.DataFrame(vals).to_csv(R/f'INSPIRE_{name}.csv',index=False)
    (RUN/'qa/INSPIRE_EVALUATION.json').write_text(json.dumps(
        {'adaptation_n':len(a),'adaptation_events':int(a.y.sum()),'test_n':len(b),'test_events':int(y.sum()),
         'patient_disjoint':True,'split':'Same outcome-stratified patient holdout used for prior published candidate refit',
         'frozen_cutoffs_reproduced':True,'original_models_scored':[9,9],
         'bootstrap_target':'Held-out predictions conditional on model and calibration fits',
         'rank_ties':'INSPIRE released operation ID after unique patient key for new policy comparisons'},indent=2)+'\n')

def main():
    p=pd.read_csv(RUN/'private/IECV_PREDICTIONS.csv',dtype={'Sex':str,'TumorGroup':str,'TumorSite':str})
    tasks=list(p.groupby(['cohort','model']))
    out=Parallel(n_jobs=min(len(os.sched_getaffinity(0)),len(tasks)+1))(
        [delayed(run_china)(key,d) for key,d in tasks]+[delayed(run_target)()])
    for j,k in enumerate(['CAPACITY','METRICS','CALIBRATION','DCA','HANDOVER']):
        pd.DataFrame([row for val in out[:-1] for row in val[j]]).to_csv(R/f'CHINA_{k}.csv',index=False)
    print('China IECV and INSPIRE diagnostic tables completed',flush=True)

if __name__=='__main__':
    main()

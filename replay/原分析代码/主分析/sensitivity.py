"""Post-review checks of outcome definition, process dependence, and equal total capacity."""
from pathlib import Path
import json
import runpy
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar
from scipy.stats import t
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from iecv import ROOT, RUN, load, fold_fit
from evaluate import R, CAP, weights, capture_table, mask20, ordered, load_target
from evaluate import dca, solve

def match(frame, ref, alt, family_size=1):
    semantic=[('all_AKI',frame.y.to_numpy()),('stage_2_3',frame.stage.ge(2).to_numpy(dtype=int))]
    if 'stage72' in frame:
        semantic.append(('stage_2_3_72h',frame.stage72.ge(2).to_numpy(dtype=int)))
    vals=[]
    w=weights(frame)
    for outcome,y in semantic:
        arr=np.zeros((len(w),14),dtype=int)
        for h in frame.center.unique():
            ids=np.flatnonzero(frame.center.eq(h))
            f=frame.iloc[ids]
            r=ordered(f,ref[ids]); a=ordered(f,alt[ids])
            V=w[:,ids]
            k=(V.sum(axis=1)+4)//5
            def select(order, slots):
                out=np.empty_like(V)
                m=V[:,order]
                out[:,order]=np.clip(slots[:,None]-np.cumsum(m,axis=1)+m,0,m)
                return out
            first=select(r,k); second=select(a,k)
            if outcome=='stage_2_3_72h':
                # Preserve both original lists at 484 and exclude prior KRT from each decision
                # including any pure-preop extension.
                use=(~f.prior_rrt_pos).to_numpy()
                first=first*use
                second=second*use
            union=np.maximum(first,second)
            total=union.sum(axis=1)
            if outcome=='stage_2_3_72h':
                k2=total+(select(r,total)*(~use)).sum(axis=1)
                pure=select(r,k2)*use
            else:
                pure=select(r,total)
            assert np.array_equal(pure.sum(axis=1),total)
            e=np.maximum(second-first,0)
            l=np.maximum(first-second,0)
            yf=y[ids]
            arr+=np.column_stack([V.sum(axis=1),V@yf,first.sum(axis=1),second.sum(axis=1),
                     total,first@yf,second@yf,union@yf,pure@yf,(union-pure)@yf,
                     e.sum(axis=1),l.sum(axis=1),e@yf,l@yf])
        cols=['n','events','pre_k','end_k','total_k','pre_captured','end_captured','union_captured',
              'one_stage_same_n_captured','increment_over_equal_capacity','entered','exited',
              'entry_captured','exit_captured']
        vals.extend(dict(outcome=outcome,metric=c,estimate=int(arr[0,i]),
                         lower95=float(np.quantile(arr[1:,i],.025)),upper95=float(np.quantile(arr[1:,i],.975)),
                         **({'family_size': family_size,
                             'family_lower': float(np.quantile(arr[1:,i],.025/family_size)),
                             'family_upper': float(np.quantile(arr[1:,i],1-.025/family_size))}
                            if family_size>1 else {}))
                    for i,c in enumerate(cols))
    return vals

def analyze_new_sensitivities():
    all_data,spec=load()
    replay=pd.read_csv(RUN/'private/ENDPOINT_REPLAY.csv').set_index('excel_row')
    jobs=[]
    new28={}
    for key,f in all_data.items():
        sp={k:s for k,s in spec.items() if key=='paired' or k<38}
        lab=f.assign(y=f.excel_row.map(replay.binned_laboratory).astype(int),
                     stage=f.excel_row.map(replay.binned_stage23).astype(int)*2)
        no={k-int(k>9):([c for c in s[0] if c!='PreopHospitalDays'],s[1]) for k,s in sp.items()}
        new28[key]=sp
        for center in sorted(f.center.unique()):
            jobs.append(('day_binned_labs',key,lab,sp,center))
            jobs.append(('no_preop_hospital_days',key,f,no,center))
    results=Parallel(n_jobs=len(jobs))(delayed(fold_fit)(c,f,sp,'ridge',h) for lab,c,f,sp,h in jobs)
    rows=[]
    for (analysis,cohort),part in zip([(s,c) for s,c,*_ in jobs],results):
        p,_=part
        p=p.rename(columns={'p26':'p27','p37':'p38'}).assign(analysis=analysis)
        rows.append(p)
    f=pd.concat(rows,ignore_index=True)
    compare=[]
    for (lab,c),p in f.groupby(['analysis','cohort']):
        p=p.sort_values('excel_row').assign(sort_key=lambda x:x.excel_row).reset_index(drop=True)
        z,_=capture_table(p,{k:p[k].to_numpy() for k in ['p9','p27','p38'] if p[k].notna().all()})
        compare += [dict(analysis=lab,cohort=c,**a) for a in z]
    pd.DataFrame(compare).to_csv(R/'CHINA_SENSITIVITIES.csv',index=False)

def external_match():
    frame,_,_=load_target()
    train,test=train_test_split(np.arange(len(frame)),test_size=.4,random_state=20261125,stratify=frame.y)
    test=test[np.argsort(frame.op_id.to_numpy()[test],kind='stable')]
    a,b=frame.iloc[train],frame.iloc[test].copy()
    inputs=json.loads((RUN/'qa/INSPIRE_EXTRACTION.json').read_text())['columns']
    pred={}
    for name in ['expanded17','operation_end23']:
        pipe=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),
                           LogisticRegression(C=1,max_iter=2000))
        pipe.fit(a[inputs[name]],a.y)
        pred[name]=pipe.predict_proba(b[inputs[name]])[:,1]
    source=ROOT/'writing_runs/eclinicalmedicine_20261125/sequential_care_revision_20261125/materials/source_code_snapshots/run_scenarios.py'
    archived=runpy.run_path(str(source))
    fn=archived['retrieve_endpoints']
    old=ROOT/'outputs/public_eligibility_refinement_20261022_v1'
    fn.__globals__.update(OLD=old,PROJECT=ROOT)
    meta=pd.read_csv(old/'PRIVATE_COMMON6_METADATA.csv').set_index('record_key').loc[b.index]
    profile=pd.read_csv(old/'PRIVATE_FIRST_OPERATION_PROFILE.csv').set_index('op_id').loc[meta.op_id]
    endpoints=fn(meta,profile,b.y.to_numpy())
    assert endpoints.stage72.ge(2).sum()==18 and endpoints.prior_rrt_pos.sum()>=1
    b['stage72']=endpoints.stage72.to_numpy()
    b['prior_rrt_pos']=endpoints.prior_rrt_pos.to_numpy()
    b=b.reset_index(drop=True)
    return match(b,pred['expanded17'],pred['operation_end23'])

def integrated(frame, ref, alt):
    from evaluate import capture
    w=weights(frame)
    k,r=capture(frame,ref,w)
    _,s=capture(frame,alt,w)
    a=(CAP>=10)
    q=(CAP[a]/100)
    scale=(q.max()-q.min())
    z=np.trapezoid((s-r)[:,a],x=q,axis=1)/scale
    cn=1000*z/w.sum(axis=1)
    frac=np.trapezoid((s-r)[:,a],x=q,axis=1)/scale
    den=w@frame.y.to_numpy()
    yf=100*frac/np.where(den>0,den,np.nan)
    bycap=[]
    for c in (10,20,30):
        i=np.flatnonzero(CAP==c)[0]
        bycap.append(dict(cap=c,k=int(k[0,i]),ref=int(r[0,i]),alt=int(s[0,i])))
    return cn,yf,bycap

def meta(china):
    rows=[]
    for key,ref,alt in [('full','p9','p27'),('paired','p27','p38')]:
        frame=china.loc[china.cohort.eq(key)].copy()
        cdata=[]
        for h,g in frame.groupby('center'):
            count,recall,detail=integrated(g,g[ref].to_numpy(),g[alt].to_numpy())
            var=np.var(count[1:],ddof=1)
            q=np.quantile(count[1:],[.025,.975])
            rows.append(dict(cohort=key,center=h,n=len(g),events=g.y.sum(),
                             effect=count[0],low=q[0],high=q[1],variance=var))
            if var>0:cdata.append((count[0],var))
        z,v=np.array(cdata).T
        def objective(v2):
            wi=1/(v+v2)
            mean=(wi@z)/wi.sum()
            return (np.log(v+v2).sum()+np.log(wi.sum())+wi@((z-mean)**2))/2
        hi=max(50,100*float(np.var(z,ddof=1)))
        tau=max(0,minimize_scalar(objective,bounds=(0,hi),method='bounded').x)
        if objective(0)<=objective(tau):tau=0
        wi=1/(v+tau); mean=(wi@z)/wi.sum()
        kh=max(1,wi@((z-mean)**2)/(len(z)-1))
        se=np.sqrt(kh/wi.sum()); q=t.ppf(.975,len(z)-1)
        w0=1/v; fixed=(w0@z)/w0.sum(); Q=w0@((z-fixed)**2)
        rows.append(dict(cohort=key,center='REML',n=len(frame),events=frame.y.sum(),effect=mean,low=mean-q*se,
                         high=mean+q*se,variance=se**2,tau2=tau,I2=max(0,1-(len(z)-1)/Q) if Q>0 else 0,
                         contributing_centers=len(z)))
    pd.DataFrame(rows).to_csv(R/'CHINA_CENTER_META.csv',index=False)

def aggregate():
    p=pd.read_csv(RUN/'private/IECV_PREDICTIONS.csv').query("model == 'ridge'").assign(sort_key=lambda x:x.excel_row)
    m=Parallel(n_jobs=4)([delayed(external_match)(),delayed(meta)(p),
                           delayed(analyze_one)(p.loc[p.cohort.eq('full')],'full','p9','p27'),
                           delayed(analyze_one)(p.loc[p.cohort.eq('paired')],'paired','p27','p38')])
    pd.DataFrame([dict(cohort='INSPIRE',**r) for r in m[0]]+m[2][1]+m[3][1]).to_csv(R/'EQUAL_TOTAL_CAPACITY.csv',index=False)
    pd.DataFrame([m[2][0],m[3][0]]).to_csv(R/'INTEGRATED_CAPACITY.csv',index=False)
    for dataset in ['CHINA','INSPIRE']:
        f=pd.read_csv(R/f'{dataset}_DCA.csv')
        keys=['threshold','feature']+(['cohort','model'] if dataset=='CHINA' else ['view'])
        ref=f.loc[f.policy.eq('assess_all'),keys+['nb']].rename(columns={'nb':'nb_assess_all'})
        f=f.merge(ref,on=keys,validate='many_to_one')
        f['net_reduction_per100_vs_assess_all']=100*(f.nb-f.nb_assess_all)*(1-f.threshold)/f.threshold
        f.to_csv(R/f'{dataset}_DCA.csv',index=False)

def analyze_one(f,name,ref,alt):
    f=f.reset_index(drop=True)
    z,r,bycap=integrated(f,f[ref].to_numpy(),f[alt].to_numpy())
    a,b=np.quantile(z[1:],[.025,.975]);c,d=np.quantile(r[1:],[.025,.975])
    row=dict(cohort=name,delta_per1000=z[0],low=a,high=b,recall_difference_pp=r[0],recall_low=c,recall_high=d,
             capacities=json.dumps(bycap))
    return row,[dict(cohort=name,**a) for a in match(f,f[ref].to_numpy(),f[alt].to_numpy())]

if __name__=='__main__':
    raise SystemExit('Import the module and invoke the required analysis explicitly.')

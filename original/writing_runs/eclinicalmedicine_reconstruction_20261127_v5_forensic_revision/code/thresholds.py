"""Compare cutoff-based policies, record smooth calibration error, and audit arithmetic."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import train_test_split
from evaluate import R, RUN, load_target, solve, mask20, dca

def net_vs_all(y,p,actions):
    frame=pd.DataFrame(dca(y,p,actions))
    full=frame.loc[frame.policy.eq('assess_all')].set_index('threshold').nb
    frame['net_reduction_per100_vs_assess_all']=100*(frame.nb-frame.threshold.map(full))*(1-frame.threshold)/frame.threshold
    return frame

def main():
    allf,raw,cutoffs=load_target()
    train,test=train_test_split(np.arange(len(allf)),test_size=.4,random_state=20261125,stratify=allf.y)
    test=test[np.argsort(allf.op_id.to_numpy()[test],kind='stable')]
    testset=allf.iloc[test]
    yall=allf.y.to_numpy()
    yt=testset.y.to_numpy()
    ya=yall[train]
    all_rows=[]
    cal=pd.read_csv(R/'INSPIRE_CALIBRATION.csv')
    serrors=[]
    for line,p in raw.items():
        c=cutoffs[line]
        l=logit(np.clip(p,1e-8,1-1e-8))
        a=l[train]
        af=np.ones((len(a),1))
        intercept=solve(af,ya,fixed=a)[0]
        coefs=solve(np.c_[af,a],ya)
        z=l[test]
        calibrated={'source_calibrated':p[test],'local_intercept':expit(z+intercept),
                    'local_intercept_slope':expit(coefs[0]+coefs[1]*z)}
        menu=[('all_6043','source_calibrated',p,yall,allf)]
        menu.extend(('test_2418',k,v,yt,testset) for k,v in calibrated.items())
        for sample,name,s,y,data in menu:
            actions={'source_numeric_cutoff':s>=c,'capacity20':mask20(data,s)}
            frame=net_vs_all(y,s,actions).assign(sample=sample,line=line,probabilities=name,source_cutoff=c)
            all_rows.append(frame)
        for view,p0 in calibrated.items():
            curve=cal.loc[cal.feature.eq(line)&cal.view.eq(view)]
            xx=curve.predicted.to_numpy()
            ok=(p0>=xx.min()) & (p0<=xx.max())
            abs_error=np.abs(np.interp(p0[ok],xx,curve.observed)-p0[ok])
            serrors.append(dict(line=line,view=view,scored=int(ok.sum()),total=len(p0),
                                ICI_central=float(abs_error.mean()),Emax_central=float(abs_error.max()),
                                supported_score_min=xx.min(),supported_score_max=xx.max()))
    pd.concat(all_rows,ignore_index=True).to_csv(R/'INSPIRE_THRESHOLD_DCA.csv',index=False)
    pd.DataFrame(serrors).to_csv(R/'INSPIRE_CALIBRATION_ERRORS.csv',index=False)

if __name__=='__main__':
    main()

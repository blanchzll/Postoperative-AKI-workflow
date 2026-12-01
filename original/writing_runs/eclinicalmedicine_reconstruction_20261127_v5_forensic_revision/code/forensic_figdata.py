"""Aggregate discrimination curves and score support for the figure panels."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split

from evaluate import R, RUN, load_target


def main():
    x = pd.read_csv(RUN/'private/IECV_PREDICTIONS.csv').query("cohort=='paired' and model=='ridge'")
    raw, frozen, _ = load_target()
    assert len(x)==2428 and x.y.sum()==138 and len(raw)==6043 and raw.y.sum()==253
    curves, metrics = [], []
    def summarize(cohort, feature, y, p):
        fp,tp,_=roc_curve(y,p)
        precision,recall,_=precision_recall_curve(y,p)
        rounding_grid=np.linspace(0,1,201)
        for curve, xs, ys in [('roc',fp,tp),('pr',recall[::-1],precision[::-1])]:
            summary=np.interp(rounding_grid,xs,ys)
            curves.append(pd.DataFrame(dict(cohort=cohort,feature=feature,curve=curve,
                                           x=rounding_grid,y=summary.round(4))))
        metrics.append(dict(cohort=cohort,feature=feature,n=len(y),events=int(y.sum()),auroc=auc(fp,tp),
                       ap=average_precision_score(y,p)))
    for feature in ['p9','p27','p38']:
        summarize('China paired',feature,x.y,x[feature])
    for feature,p in frozen.items():
        summarize('INSPIRE source validation',feature,raw.y,p)
    pd.concat(curves,ignore_index=True).to_csv(R/'FORENSIC_DISCRIMINATION_CURVES.csv',index=False)
    pd.DataFrame(metrics).to_csv(R/'FORENSIC_DISCRIMINATION_METRICS.csv',index=False)
    train,test=train_test_split(np.arange(len(raw)),test_size=.4,random_state=20261125,stratify=raw.y)
    coefs=pd.read_csv(R/'INSPIRE_UPDATE_COEFFICIENTS.csv')
    rows=[]
    for name,p in frozen.items():
        k=coefs.loc[coefs.line.eq(name)].iloc[0]
        predictions={'source':p[test],'intercept_and_slope':expit(k.intercept_joint+k.slope_joint*logit(np.clip(p[test],1e-8,1-1e-8)))}
        for view,score in predictions.items():
            edges=np.linspace(0,100,51)
            counts,_=np.histogram(100*score,bins=edges)
            assert counts.sum()==len(test)
            rows.extend(dict(feature=name,view=view,left=l,right=r,n=int(n),percent=100*n/len(test))
                        for l,r,n in zip(edges[:-1],edges[1:],counts))
    pd.DataFrame(rows).to_csv(R/'FORENSIC_INSPIRE_SCORE_DISTRIBUTION.csv',index=False)


if __name__=='__main__':
    main()

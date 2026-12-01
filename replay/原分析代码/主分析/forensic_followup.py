"""Fit additional prespecified checks using the locked Chinese model partitions."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from evaluate import R
from iecv import RUN, fold_fit, fold_masks, load
from sensitivity import integrated


def main():
    data, specs = load()
    full, paired = data['full'], data['paired']
    enc = ['Height','BMI','ASA']
    num, cat = specs[27]
    assert set(enc).issubset(num+cat)
    support = ([f for f in num if f not in enc],[f for f in cat if f not in enc])
    families = Parallel(n_jobs=5)(
        delayed(fold_fit)('full',full,{9:specs[9],24:support},'ridge',int(h))
        for h in sorted(full.center.unique()))
    pred = pd.concat([p for p,_ in families]).sort_values('excel_row').assign(sort_key=lambda d:d.excel_row)
    p=pred
    res, _, cap = integrated(p,p.p9.to_numpy(),p.p24.to_numpy())
    pd.DataFrame([dict(comparison='24 vs 9, omit height, BMI and ASA',n=len(p),events=int(p.y.sum()),
                       per_1000=res[0],lo=np.quantile(res[1:],.025),hi=np.quantile(res[1:],.975),
                       **{f'at_{v["cap"]}_expanded_minus_compact':v["alt"]-v["ref"] for v in cap})]).to_csv(
                       R/'FORENSIC_CHINA_COMMON_PREDICTORS.csv',index=False)
    summary=[]
    for cohort,f in data.items():
        for h in sorted(f.center.unique()):
            training,is_test=fold_masks(f,h)
            pool=f.loc[training]
            for k in sorted(pool.center.unique()):
                inner,validation=fold_masks(pool,k)
                summary.append(dict(cohort=cohort,outer_hospital=h,inner_valid_hospital=k,
                      train_n=int(inner.sum()),train_events=int(pool.loc[inner,'y'].sum()),
                      validation_n=int(validation.sum()),validation_events=int(pool.loc[validation,'y'].sum())))
    pd.DataFrame(summary).to_csv(R/'FORENSIC_IECV_INNER_COUNTS.csv',index=False)
    replay = pd.read_csv(RUN/'private/ENDPOINT_REPLAY.csv')
    summary=[]
    for recorded, lab in [(1,1),(1,0),(0,1)]:
        selector=replay.stage.ge(2).eq(recorded)&replay.binned_stage23.eq(lab)
        sub=replay.loc[selector]
        assert len(sub)
        summary.append(dict(recorded_stage23=recorded,lab_stage23=lab,operations=len(sub),
                            original_clinical=int(sub.original.sum()),confirmed_acute_krt=int(sub.acute_rrt.sum()),
                            relative_creatinine_branch=int(sub.relative.sum())))
    pd.DataFrame(summary).to_csv(R/'FORENSIC_SEVERE_BRANCHES.csv',index=False)


if __name__=='__main__':
    main()

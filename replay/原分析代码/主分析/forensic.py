"""Check aggregate selection, endpoint concordance and assumed missing-value encodings."""
import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import R, RUN, SEED, dca, decision, mask20, perf
from sensitivity import integrated, match


def china():
    pred = pd.read_csv(RUN/'private/IECV_PREDICTIONS.csv').query("model=='ridge'")
    pred = pred.sort_values('excel_row').assign(sort_key=lambda x: x.excel_row)
    full = pred.query("cohort=='full'").copy()
    paired = pred.query("cohort=='paired'").copy()
    replay = pd.read_csv(RUN/'private/ENDPOINT_REPLAY.csv')
    f = full.merge(replay.drop(columns=['y','stage']), on='excel_row', validate='1:1')
    assert len(f) == 3710 and len(paired) == 2428
    f['status'] = np.where(f.excel_row.isin(paired.excel_row),'included','excluded')
    f['recorded_23'] = f.stage.ge(2)
    f['from_2022'] = pd.to_datetime(f.surgery_date, format='ISO8601').dt.year.ge(2022)
    cols = ['y','recorded_23','acute_rrt','binned_laboratory','binned_stage23']
    by_selection = f.groupby(['center','status']).agg(n=('y','size'), **{col:(col,'sum') for col in cols}).reset_index()
    for col in cols:
        by_selection[col] = by_selection[col].astype(int)
    by_selection.to_csv(R/'FORENSIC_CHINA_SELECTION.csv', index=False)
    stage_krt=f.loc[f.y.eq(1)].groupby(['status','stage']).agg(n=('y','size'),acute_krt=('acute_rrt','sum'))
    assert stage_krt.n.sum()==205 and stage_krt.acute_krt.sum()==21
    stage_krt.astype(int).to_csv(R/'FORENSIC_CHINA_STAGE_KRT.csv')
    f.groupby(['from_2022','center']).agg(n=('y','size'), **{col:(col,'sum') for col in cols}).to_csv(R/'FORENSIC_CHINA_PERIOD.csv')
    for csv_name, left, right in [('FORENSIC_ANY_AGREEMENT','y','binned_laboratory'),
                                  ('FORENSIC_SEVERE_AGREEMENT','recorded_23','binned_stage23')]:
        pd.crosstab(f[left].astype(int),f[right].astype(int)).to_csv(R/(csv_name+'.csv'))
    rows = []
    for name, subset in [('all_hospitals',full),('exclude_hospital_1',full.query('center!=1'))]:
        effect, _, _ = integrated(subset, subset.p9.to_numpy(), subset.p27.to_numpy())
        rows.append(dict(sample=name,n=len(subset),events=int(subset.y.sum()),
                         per_1000=effect[0],lo=np.quantile(effect[1:],.025),hi=np.quantile(effect[1:],.975)))
    pd.DataFrame(rows).to_csv(R/'FORENSIC_CHINA_CENTER_INFLUENCE.csv',index=False)
    paired['stage1'] = paired.stage.eq(1)
    rows = pd.DataFrame(match(paired, paired.p27.to_numpy(), paired.p38.to_numpy(), family_size=4))
    rows.to_csv(R/'FORENSIC_CHINA_EQUAL_INTERVALS.csv',index=False)
    public = pd.DataFrame([{'outcome':'stage_1','metric':col,'estimate':int(
        rows.loc[(rows.outcome=='all_AKI') & (rows.metric==col),'estimate'].iloc[0]-
        rows.loc[(rows.outcome=='stage_2_3') & (rows.metric==col),'estimate'].iloc[0])}
        for col in ['entry_captured','exit_captured','union_captured','one_stage_same_n_captured',
                    'increment_over_equal_capacity']])
    public.to_csv(R/'FORENSIC_CHINA_STAGE1.csv',index=False)
    return rows


def inspire():
    f = pd.read_csv(RUN/'private/INSPIRE_COHORT.csv', dtype={'group_hash':str})
    assert len(f) == 6043 and f.op_id.is_unique and f.group_hash.is_unique
    f['center'] = 'INSPIRE'
    f['sort_key'] = f.op_id
    train, test = train_test_split(np.arange(len(f)), test_size=.4, random_state=20261125, stratify=f.y)
    test = test[np.argsort(f.op_id.to_numpy()[test],kind='stable')]
    a, b = f.iloc[train].copy(), f.iloc[test].copy()
    cols = json.loads((RUN/'qa/INSPIRE_EXTRACTION.json').read_text())['columns']['operation_end23']
    sparse = ['hes_ml','rbc_units']
    observed = []
    for col in sparse:
        for key, series in [('All', f[col]),('Training', a[col]),('Holdout',b[col])]:
            observed.append(dict(predictor=col, sample=key,n=len(series),missing=int(series.isna().sum()),
                                 explicit_zero=int(series.eq(0).sum()),positive=int(series.gt(0).sum())))
    pd.DataFrame(observed).to_csv(R/'FORENSIC_INSPIRE_SPARSE_FIELDS.csv',index=False)
    rows = []
    for scenario in ['Reference, median plus indicators','Omit HES and RBC',
                     'Assume unrecorded HES and RBC zero, retain indicators',
                     'Reference encoding, log transforms and training-only ridge tuning']:
        A, B = a.copy(), b.copy()
        features = list(cols)
        if scenario.startswith('Omit'):
            features = [col for col in cols if col not in sparse]
        if scenario.startswith('Assume'):
            for col in sparse:
                indicator = col+'_unrecorded'
                features.append(indicator)
                for table in (A,B):
                    table[indicator] = table[col].isna().astype(int)
                    table[col] = table[col].fillna(0)
        tuned = scenario.startswith('Reference encoding')
        if tuned:
            for col in ['est_blood_loss','hes_ml','rbc_units','preadmission_days','duration_min']:
                for table in (A,B):
                    assert table[col].dropna().min() >= 0
                    table[col] = np.log1p(table[col])
        model = make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),
                              LogisticRegression(C=1,max_iter=2000,random_state=SEED))
        if tuned:
            model = GridSearchCV(model,{'logisticregression__C':np.logspace(-3,2,21)},scoring='neg_log_loss',
                                 cv=StratifiedKFold(5,shuffle=True,random_state=SEED),n_jobs=8)
        model.fit(A[features],A.y)
        p = model.predict_proba(B[features])[:,1]
        y = B.y.to_numpy()
        row = dict(scenario=scenario, c=float(model.best_params_['logisticregression__C']) if tuned else 1.,
                   **perf(y,p))
        selected = mask20(B,p)
        row.update(decision(y,selected),stage23_captured=int(B.stage.ge(2).to_numpy()[selected].sum()))
        rows.append(row)
    expected = pd.read_csv(R/'INSPIRE_METRICS.csv').query("feature=='operation_end23' and group=='overall'").iloc[0]
    for metric in ['auroc','auprc','slope','oe','k','tp']:
        assert np.isclose(rows[0][metric],expected[metric]), (metric, rows[0][metric], expected[metric])
    pd.DataFrame(rows).to_csv(R/'FORENSIC_INSPIRE_ENCODING.csv',index=False)


if __name__=='__main__':
    china()
    inspire()

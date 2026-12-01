"""Patient-disjoint internal-external CV of locked predictors and recorded outcomes."""
from pathlib import Path
import hashlib
import json
import os
import warnings

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
LOCK = ROOT / 'outputs/full_data_audit_20261025_v1/candidate_release'
SEED = 20261126
FAMILIES = {
    'ridge': [(c,) for c in (.001, .01, .1, 1, 10)],
    'elastic_net': [(c, r) for c in (.01, .1, 1) for r in (.25, .5)],
    'shallow_gbdt': [(d, n, l2) for d in (1, 2) for n in (60, 150) for l2 in (1, 10)],
}
COMPACT = ['Age', 'Sex', 'PreopCr', 'PreopBUN', 'PreopAlb', 'PreopHb', 'Diabetes',
           'Hypertension', 'HeartDisease']

def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

def preprocessing(numeric, categorical):
    return ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                              StandardScaler()), numeric),
        ('cat', make_pipeline(SimpleImputer(strategy='most_frequent', keep_empty_features=True),
                              OneHotEncoder(handle_unknown='ignore', sparse_output=False)), categorical),
    ])

def classifier(family, params):
    if family == 'ridge':
        return LogisticRegression(C=params[0], solver='lbfgs', max_iter=3000)
    if family == 'elastic_net':
        return LogisticRegression(C=params[0], l1_ratio=params[1], penalty='elasticnet',
                                  solver='saga', max_iter=8000, tol=2e-4, random_state=SEED)
    depth, iterations, strength = params
    return HistGradientBoostingClassifier(max_depth=depth, max_iter=iterations, learning_rate=.05,
                                           l2_regularization=strength, min_samples_leaf=25,
                                           early_stopping=False, random_state=SEED)

def fold_masks(frame, center):
    test = frame.center.eq(center)
    return ~test & ~frame.group_hash.isin(frame.loc[test, 'group_hash']), test

def fold_fit(cohort, frame, specs, family, center):
    warnings.filterwarnings('error', category=ConvergenceWarning)
    train_mask, test_mask = fold_masks(frame, center)
    train, test = frame.loc[train_mask], frame.loc[test_mask]
    assert set(train.group_hash).isdisjoint(test.group_hash)
    assert train.y.nunique() == 2
    inner = [fold_masks(train, c) for c in sorted(train.center.unique())]
    assert all(train.loc[a,'y'].nunique() == 2 and b.any() for a,b in inner)
    folds = []
    predictions = test[['excel_row','group_hash','center','surgery_date','y','stage','Sex','Age','TumorGroup','TumorSite']].copy()
    for width, (num, cat) in specs.items():
        assert len(num) + len(cat) == width
        losses = np.zeros(len(FAMILIES[family]))
        nvalidation = 0
        for inner_train, inner_test in inner:
            layer = preprocessing(num, cat)
            xi = layer.fit_transform(train.loc[inner_train])
            xv = layer.transform(train.loc[inner_test])
            yi = train.loc[inner_train, 'y']
            yv = train.loc[inner_test, 'y']
            nvalidation += len(yv)
            for idx, conf in enumerate(FAMILIES[family]):
                fit = classifier(family, conf).fit(xi, yi)
                losses[idx] += log_loss(yv, fit.predict_proba(xv)[:,1], labels=[0,1], normalize=False)
        idx = int(np.argmin(losses))
        selected = FAMILIES[family][idx]
        layer = preprocessing(num, cat)
        basis = layer.fit_transform(train)
        fit = classifier(family, selected).fit(basis, train.y)
        predictions[f'p{width}'] = fit.predict_proba(layer.transform(test))[:,1]
        folds.append({'cohort':cohort, 'model':family,'test_center':int(center),'width':width,
                      'train_n':len(train),'train_events':int(train.y.sum()),'test_n':len(test),
                      'test_events':int(test.y.sum()),'test_patients':int(test.group_hash.nunique()),
                      'cross_center_rows_excluded':int((~train_mask & ~test_mask).sum()),
                      'inner_n':nvalidation,'inner_logloss':float(losses[idx]/nvalidation),
                      'selected':json.dumps(selected)})
    predictions['model'] = family
    predictions['cohort'] = cohort
    print(cohort, family, center, 'done', flush=True)
    return predictions, folds

def load():
    manifest = json.loads((LOCK/'MANIFEST.json').read_text())['files']
    for fn, h in manifest.items():
        assert digest(LOCK/fn) == h, fn
    specs = json.loads((LOCK/'inputs/FEATURE_SPECS.json').read_text())
    pre = specs['preop']
    end = specs['endop']
    assert set(pre['num']+pre['cat']).issubset(end['num']+end['cat'])
    sp = {9: ([c for c in pre['num'] if c in COMPACT],
              [c for c in pre['cat'] if c in COMPACT]),
          27: (pre['num'],pre['cat']),38: (end['num'],end['cat'])}
    data = {}
    for cohort, stem, feat, n, events in [('full', 'preop', 'preop_preop', 3710, 205),
                                          ('paired', 'paired', 'paired_endop', 2428, 138)]:
        meta = pd.read_csv(LOCK/f'inputs/{stem}_metadata.csv')
        x = pd.read_csv(LOCK/f'inputs/{feat}_features.csv', dtype={c:'str' for c in end['cat']})
        data[cohort] = meta.merge(x, on='excel_row', validate='one_to_one').sort_values('excel_row')
        assert len(data[cohort]) == len(meta) == len(x) == n
        assert data[cohort].y.sum() == events and data[cohort].group_hash.notna().all()
    assert len(data['full'].center.unique()) == 5 and set(data['paired'].excel_row) <= set(data['full'].excel_row)
    return data, sp

def main():
    data, specs = load()
    jobs = [(name, df, {k:s for k,s in specs.items() if name=='paired' or k<38}, f, h)
            for name,df in data.items() for f in FAMILIES for h in sorted(df.center.unique())]
    workers = min(len(jobs), len(os.sched_getaffinity(0)))
    print('Independent hospital/model tasks',len(jobs),'workers',workers,flush=True)
    out = Parallel(n_jobs=workers, backend='loky')(delayed(fold_fit)(*args) for args in jobs)
    phat = pd.concat(p for p,_ in out)
    for (c,f),z in phat.groupby(['cohort','model']):
        assert list(sorted(z.excel_row)) == list(data[c].excel_row)
        assert z.filter(regex=r'^p(9|27)$').notna().all().all()
        if c=='paired': assert z.p38.notna().all()
    phat.to_csv(RUN/'private/IECV_PREDICTIONS.csv',index=False)
    pd.DataFrame(row for _, fold in out for row in fold).to_csv(RUN/'results/IECV_FOLDS.csv',index=False)
    (RUN/'qa/IECV_ACCEPTANCE.json').write_text(json.dumps({
        'status':'PASS','manifest_sha256':digest(LOCK/'MANIFEST.json'),'outer_tasks':len(jobs),
        'model_grids':FAMILIES,'seed':SEED,'training_only_preprocessing':True,
        'outer_patient_disjoint':True,'inner_patient_disjoint':True,
        'bootstrap_target':'Conditional on leave-hospital-out scores'}, indent=2)+'\n')

if __name__ == '__main__':
    main()

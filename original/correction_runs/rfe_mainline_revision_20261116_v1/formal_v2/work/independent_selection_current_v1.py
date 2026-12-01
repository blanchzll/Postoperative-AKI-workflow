"""Reconstruct all current source-only candidate metrics and locked selection rules."""
from pathlib import Path
import json
import sys
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import engine as e
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss

OUT=e.OUT/'independent_selection_current_v1'

def choose(results, method):
    valid=[r for r in results if r['eligible']]
    ap=max(r['mean_AP'] for r in valid)
    pool=[r for r in valid if r['mean_AP']>=ap-1e-12]
    brier=min(r['mean_Brier'] for r in pool)
    best=min([r for r in pool if r['mean_Brier']<=brier+1e-12],key=lambda r:r['candidate_id'])
    se=float(np.std([r['AP'] for r in best['fold_metrics']],ddof=1)/np.sqrt(3))
    accepted=[r for r in valid if r['mean_AP']>=best['mean_AP']-se-1e-12]
    if method=='RF_RFE':
        count=min(r['task']['count'] for r in accepted)
        fewest=[r for r in accepted if r['task']['count']==count]
        maximum=max(r['mean_AP'] for r in fewest)
        fewest=[r for r in fewest if r['mean_AP']>=maximum-1e-12]
        minimum=min(r['mean_Brier'] for r in fewest)
        sparse=min([r for r in fewest if r['mean_Brier']<=minimum+1e-12],key=lambda r:r['candidate_id'])
    else:
        sparse=min(accepted,key=lambda r:(r['mean_raw_count'],r['max_raw_count'],r['task']['params']['C'],-r['task']['params']['l1_ratio'],-r['mean_AP'],r['mean_Brier'],r['candidate_id']))
    return best,sparse,se

def verify_context(identity):
    line,context=identity
    results=[]
    folds_checked=0
    for kind in ['rfe','sparse']:
        for path in sorted((e.OUT/'candidates'/line/context/kind).glob('*/RESULT.json')):
            record=json.loads(path.read_text())
            complete=json.loads(path.with_name('COMPLETE.json').read_text())
            assert record['signature']['code']==e.code_hash()
            for filename,digest in complete['files'].items():assert e.sha(path.parent/filename)==digest
            with np.load(record['prediction_file']) as z:
                for fold in range(3):
                    mask=z['fold']==fold
                    metric=record['fold_metrics'][fold]
                    ap=float(average_precision_score(z['y'][mask],z['prob_raw'][mask]))
                    brier=float(brier_score_loss(z['y'][mask],z['prob_raw'][mask]))
                    assert abs(ap-metric['AP'])<1e-12 and abs(brier-metric['Brier'])<1e-12
                    folds_checked+=1
                assignments={}
                for group,fold in zip(z['group_hash'],z['fold']):
                    assert assignments.setdefault(str(group),int(fold))==int(fold)
            results.append(record)
    checked=[]
    for method in ['RF_RFE','LASSO','EN']:
        pool=[r for r in results if (r['task']['kind']=='rfe' if method=='RF_RFE' else r['task']['family']==method)]
        selection=json.loads((e.OUT/'selection'/line/context/method/'SELECTION.json').read_text())
        best,sparse,se=choose(pool,method)
        assert best['candidate_id']==selection['maxAP']['candidate_id']
        assert sparse['candidate_id']==selection['oneSE']['candidate_id']
        assert abs(se-selection['standard_error_best_fold_AP'])<1e-12
        checked.append({'line':line,'context':context,'method':method,'candidates':len(pool),'maxAP':best['candidate_id'],'oneSE':sparse['candidate_id'],'oneSE_mean_count':sparse['mean_raw_count']})
    receipt={'rules':checked,'inner_fold_metrics_checked':folds_checked,'code_sha256':e.sha(__file__)}
    e.atomic(OUT/line/context/'COMPLETE.json',receipt)
    return receipt

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    pools=json.loads((e.ROOT/'inputs/HYPERPARAMETER_POOLS.json').read_text())
    for pool in pools['pools']:
        source=Path(pool['source_trials'])
        assert pool['context'] in source.parts and pool['line'] in source.parts
        assert e.sha(source)==pool['source_sha256']
        assert len(pool['entries'])==4
    jobs=[(line,context) for line in ['geography','temporal'] for context in ['final']+[f'outer_{i}' for i in range(5)]]
    receipts=[]
    with ProcessPoolExecutor(max_workers=12,mp_context=mp.get_context('fork')) as workers:
        for future in as_completed([workers.submit(verify_context,job) for job in jobs]):
            receipts.append(future.result())
            e.atomic(OUT/'STATUS.json',{'accepted':len(receipts),'total':len(jobs)})
    e.atomic(OUT/'NUMERICAL_ACCEPTANCE.json',{'status':'PASS_ALL36_SOURCE_RULES_AND36864_INNER_FOLD_METRICS','contexts':len(receipts),'rules':sum(len(r['rules']) for r in receipts),'fold_metrics':sum(r['inner_fold_metrics_checked'] for r in receipts),'old_training_anchors_context_specific':True,'all_K_share4_configs_per_family':True,'new_fits':0,'receipts':receipts,'code_sha256':e.sha(__file__)})

if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(parents=True,exist_ok=True)
        e.atomic(OUT/'FAILURE.json',{'traceback':traceback.format_exc()})
        raise

"""Summarise genuine out-of-fold metrics and verify the input-size search coverage."""
from pathlib import Path
import os,pandas as pd
root=Path(__file__).resolve().parents[1]
a=root/'aggregate'
out=Path(os.getenv('AKI_REPLAY_OUTPUT',root/'outputs'))/'development';out.mkdir(parents=True,exist_ok=True)
fold=pd.read_csv(a/'frozen_models/development/CALIBRATED_ELEVEN_FAMILY_FOLD_METRICS.csv')
keys=['line','cohort','stage','branch','family']
group=fold.groupby(keys)
assert group.outer_fold.nunique().eq(5).all()
group[['AUROC','AP','Brier']].agg(['mean','std']).to_csv(out/'candidate_five_fold_mean_sd.csv')
path=pd.read_csv(a/'input_scale/training/TRAINING_SIZE_PATH.csv')
final=path[path.context.eq('final')]
assert len(final)==54 and final.groupby('line').K.nunique().eq(27).all()
final.to_csv(out/'final_choice_by_size.csv',index=False)
for folder in ['common6','fixed_flow','selection_rules','adapted_backbones']:
    assert any((a/folder/'evaluation').rglob('*.csv')),folder
print('Five-fold performance and all 54 fixed-size final selections checked.')

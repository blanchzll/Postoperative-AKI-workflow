"""Recreate supplementary table T17 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

add('T17','INSPIRE: 72-hour eligibility and endpoint ascertainment',pd.DataFrame([
  ['Local holdout',2418,1,2,2415,18],['Preoperative top 20%',484,1,1,482,12],
  ['End-of-surgery top 20%',484,1,1,482,12]],
  columns=['population','original_slots','known_preop_KRT','outcome_unknown_after_KRT_exclusion','ascertainable','stage23_72h']),
  'Author-review S8; controlled methods and INSPIRE matched-capacity outputs. Unknown outcomes retain their slot.')

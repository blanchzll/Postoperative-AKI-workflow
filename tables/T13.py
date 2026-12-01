"""Recreate supplementary table T13 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

add('T13','All frozen-model SHAP summaries',S.get('SHAP_ALL_TEN_WORKFLOWS.csv'),'v16 SHAP eTable 31; raw and calibrated scales')

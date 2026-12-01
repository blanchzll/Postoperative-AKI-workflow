"""Recreate supplementary table T09 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

add('T09','Additional 600-record dataset: model performance and coverage',S.get('S15/performance.csv'),'S15/performance.csv')

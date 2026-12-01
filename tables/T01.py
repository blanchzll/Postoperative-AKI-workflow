"""Recreate supplementary table T01 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

add('T01','Cohort characteristics',S.get('original_table_1.csv'),'Author-review Table 1')

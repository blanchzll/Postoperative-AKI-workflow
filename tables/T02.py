"""Recreate supplementary table T02 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

add('T02','Held-out model performance and capture',S.get('original_table_2.csv'),'Author-review Table 2')

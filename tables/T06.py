"""Recreate supplementary table T06 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

add('T06','Matched-total estimates and paired intervals',S.get('S07/FORENSIC_CHINA_EQUAL_INTERVALS.csv'),'S07/FORENSIC_CHINA_EQUAL_INTERVALS.csv')

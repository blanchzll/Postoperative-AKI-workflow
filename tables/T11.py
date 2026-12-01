"""Recreate supplementary table T11 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

add('T11','INSPIRE: matched-capacity evaluation by endpoint',S.get('S07/EQUAL_TOTAL_CAPACITY_PAIRED.csv').query("cohort=='INSPIRE'"),'S07/EQUAL_TOTAL_CAPACITY_PAIRED.csv')

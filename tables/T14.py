"""Recreate supplementary table T14 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

add('T14','Trial planning: baseline risks and assumed effects',S.get('SCENARIOS.csv'),'SCENARIOS.csv')

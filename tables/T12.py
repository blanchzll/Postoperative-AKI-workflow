"""Recreate supplementary table T12 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

add('T12','INSPIRE: original cutoffs and local ranking',S.get('S12/INSPIRE_FROZEN_POLICY_6043.csv'),'S12/INSPIRE_FROZEN_POLICY_6043.csv')

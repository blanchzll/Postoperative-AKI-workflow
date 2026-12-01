"""Recreate supplementary table T10 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

add('T10','Additional 600-record dataset: paired differences',S.get('S15/paired_contrasts.csv'),'S15/paired_contrasts.csv')

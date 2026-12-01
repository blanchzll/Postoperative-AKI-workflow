"""Recreate supplementary table T03 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

add('T03','Selection and AKI counts by centre and capacity',S.get('centre_lists.csv'),'Controlled reconstruction from 6,138 held-out scores; data/derivation.json')

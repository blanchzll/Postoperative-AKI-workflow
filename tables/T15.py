"""Recreate supplementary table T15 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

add('T15','Trial planning: source-effect sensitivity',S.get('EFFECT_SOURCE_SENSITIVITY.csv'),'EFFECT_SOURCE_SENSITIVITY.csv')

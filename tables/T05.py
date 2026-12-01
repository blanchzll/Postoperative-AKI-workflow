"""Recreate supplementary table T05 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

add('T05','Equal total selection, matched within centre',lists('paired').query("strategy in ['pre_matched','staged']"),'Centre-level reconstruction, top 20% union')

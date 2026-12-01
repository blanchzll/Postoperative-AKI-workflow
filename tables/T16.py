"""Recreate supplementary table T16 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

add('T16','Simulated power and type I error',S.get('POWER_SIMULATION.csv'),'POWER_SIMULATION.csv')

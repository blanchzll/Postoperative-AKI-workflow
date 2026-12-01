"""Recreate supplementary table T04 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

p=summaries('paired')
cross=p.loc[['both','pre_only','end_only','neither']].copy()
cross.loc['Total']=cross.sum()
add('T04','Paired list membership at 20% capacity',cross.reset_index().rename(columns={'selected':'operations'}),'Centre-level reconstruction, top 20%')

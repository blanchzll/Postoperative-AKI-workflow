"""Recreate supplementary table T07 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

cost=S.get('STRATEGY_SELECTION_GRID.csv')
assert len(cost)==3968
for k in ['9','27','38']:
    cost['slots'+k]=[budget_slots(r.baseline_reviews,r.n,0 if k=='9' else getattr(r,'cost'+k)) for r in cost.itertuples()]
    slots=cost['slots'+k];vals=cost['capture'+k]
    assert vals.isna().equals(slots<0) and vals[slots==0].eq(0).all()
    cost['feasible'+k]=slots>=0
    cost.loc[slots<0,'slots'+k]=np.nan
add('T07','All fixed-workload scenarios, with feasible review slots',cost,'STRATEGY_SELECTION_GRID.csv')

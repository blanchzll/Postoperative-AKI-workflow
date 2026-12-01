"""Recreate supplementary table T08 from its frozen aggregate source."""
from table_support import S, pd, np, summaries, lists, budget_slots, add, out

cost=pd.read_csv(out/'T07.csv')
sel=cost[(cost['mode']=='calibrated')&(cost.budget_percent==20)&(
    ((cost.cost27==0)&(cost.cost38==0))|((cost.cost27==.05)&(cost.cost38==.10))|
    ((cost.cost27==.15)&(cost.cost38==.15)))]
add('T08','Displayed workload scenarios',sel[['line','n','events','baseline_reviews','cost27','cost38','slots9','slots27','slots38','capture9','capture27','capture38']],'T07')

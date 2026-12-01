"""Declared postoperative SCr endpoint; observed criterion times are not biological onset."""
from decimal import Decimal,InvalidOperation
import math
def derive_endpoint(records,opstart,opend,window_end):
 by={}
 for t,v in records:
  try:
   t=float(t);v=Decimal(str(v))
   if not math.isfinite(t) or not v.is_finite() or v<=0:continue
  except (ValueError,TypeError,InvalidOperation):continue
  if opstart-43200<=t<=window_end:by.setdefault(t,set()).add(v)
 prior=[t for t in by if opstart-43200<=t<opstart]
 latest=max(prior) if prior else None
 result={"baseline_time":latest,"baseline_mgdl":None,"usable_post_n":0,"y_scr":None,
         "stage_scr":None,"first_observed_criterion_time":None,
         "conflicting_timestamps":sum(len(v)>1 for v in by.values()),
         "relative_criterion":False,"absolute_criterion":False}
 if latest is None or len(by[latest])!=1:return result
 base=next(iter(by[latest]));result["baseline_mgdl"]=float(base)
 usable=sorted((t,next(iter(v))) for t,v in by.items() if len(v)==1)
 post=[(t,v) for t,v in usable if opend<t<=window_end]
 result["usable_post_n"]=len(post)
 if not post:return result
 result.update(y_scr=0,stage_scr=0)
 for t,v in post:
  relative=v>=Decimal("1.5")*base
  earlier=[u for tt,u in usable if t-2880<=tt<t]
  absolute=bool(earlier and v-min(earlier)>=Decimal("0.3"))
  result["relative_criterion"]|=relative;result["absolute_criterion"]|=absolute
  if not (relative or absolute):continue
  result["y_scr"]=1
  if result["first_observed_criterion_time"] is None:result["first_observed_criterion_time"]=t
  stage=3 if v>=3*base or v>=Decimal("4") else 2 if v>=2*base else 1
  result["stage_scr"]=max(result["stage_scr"],stage)
 return result

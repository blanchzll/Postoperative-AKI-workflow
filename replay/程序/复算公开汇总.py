"""Reproduce main article counts and trial-planning scenarios from aggregate files (Python standard library)."""
import csv
import io
import json
import math
from pathlib import Path
from statistics import NormalDist
from zipfile import ZipFile

DATA = Path(__file__).resolve().parents[1] / "资料"

def unique(rows, **criteria):
    result = [r for r in rows if all(r[k] == str(val) for k, val in criteria.items())]
    if len(result) != 1:
        raise ValueError((criteria, len(result)))
    return result[0]

def verify(label, observed, expected):
    if observed != expected:
        raise ValueError((label, observed, expected))
    print(label, json.dumps(observed, ensure_ascii=False))

def load(z, name):
    with z.open(name) as stream:
        return list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))

def plan(p0, odds_ratio, fraction):
    treated = odds_ratio*p0/(1-p0+odds_ratio*p0)
    p1 = p0 - fraction*(p0-treated)
    mean = (p0+p1)/2
    normal = NormalDist()
    num = (normal.inv_cdf(0.975)*math.sqrt(2*mean*(1-mean))
           + normal.inv_cdf(0.80)*math.sqrt(p0*(1-p0)+p1*(1-p1)))
    return 2*math.ceil((num/(p0-p1))**2)

with ZipFile(DATA/"SUPPLEMENT_DATA.zip") as z:
    metrics = load(z,"S11/CHINA_METRICS.csv")
    for cohort, expected in [("full",[[743,100],[743,105]]),
                             ("paired",[[487,58,15],[487,60,14],[487,68,14]])]:
        fields = ["k","tp"] if cohort=="full" else ["k","tp","severe_tp"]
        features = ["p9","p27"] if cohort=="full" else ["p9","p27","p38"]
        records = [unique(metrics,cohort=cohort,model="ridge",group="overall",feature=f,level="all") for f in features]
        verify(cohort,[[int(r[c]) for c in fields] for r in records],expected)
    hand = load(z,"S07/CHINA_HANDOVER.csv")
    rows = [r for r in hand if (r["cohort"],r["model"],r["ref"],r["alt"],r["rule"]) ==
            ("paired","ridge","p27","p38","fixed")]
    verify("名单进出",[sum(int(r[c]) for r in rows) for c in ["new_n","new_y","left_n","left_y","new_stage23"]],
           [111,14,111,6,0])
    equal = load(z,"S07/EQUAL_TOTAL_CAPACITY_PAIRED.csv")
    for cohort, endpoint, expected in [("paired","all_AKI",[598,66,74]),("paired","stage_2_3",[598,15,14]),
           ("INSPIRE","all_AKI",[624,62,66]),("INSPIRE","stage_2_3_72h",[623,13,14])]:
        rows = [unique(equal,cohort=cohort,outcome=endpoint,metric=m)
                for m in ["total_k","one_stage_same_n_captured","union_captured"]]
        verify(cohort+" "+endpoint,[int(float(r["estimate"])) for r in rows],expected)
    corrected = load(z,"S07/FORENSIC_CHINA_EQUAL_INTERVALS.csv")
    r=unique(corrected,outcome="all_AKI",metric="increment_over_equal_capacity")
    verify("国内区间",[int(float(r[c])) for c in ["lower95","upper95","family_lower","family_upper"]],[1,14,-1,16])
    extra = load(z,"S15/performance.csv")
    for branch, expected in [("geography",[6,8,6]),("temporal",[6,6,7])]:
        verify("600 "+branch, [int(float(unique(extra,branch=branch,model=m,metric="captured_n")["estimate"]))
                              for m in ["nine","full27","endop38"]],expected)

with (DATA/"STRATEGY_SELECTION_GRID.csv").open() as stream:
    grid=list(csv.DictReader(stream))
for line, expected in [("geography",[[232,33],[174,34],[116,30]]),("temporal",[[203,20],[152,19],[101,14]])]:
    r=unique(grid,line=line,mode="calibrated",budget_percent=20,cost27=0.05,cost38=0.1)
    n=int(r["n"])
    k=(20*n+99)//100
    pairs=[[(100*k-n*cost)//100,int(r["capture"+name])] for name,cost in [("9",0),("27",5),("38",10)]]
    verify("同预算 "+line,pairs,expected)
verify("80% 把握度总随机人数",[plan(12/482,odds,f) for odds,f in [(0.57,1),(0.60,1),(0.60,0.5)]],
       [5422,6392,28640])

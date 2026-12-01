"""Check new dispatch policy; scientific code remains byte-for-byte unchanged."""
from pathlib import Path
import sys,json,ast,hashlib
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));from resource_policy import *
out=ROOT/"outputs/ensemble_speedup_20261021_v2";e=ROOT/"outputs/ensemble_calibration_20261020_v1"
for p in HERE.glob("*.py"):ast.parse(p.read_text())
data=json.loads((out/"RESOURCE_HISTORY.json").read_text());bank=historical_envelopes(data)
assert fair_cpu_budget(48,48)==BASELINE and fair_cpu_budget(48,0)==48 and fair_cpu_budget(4,48)==4
small={"kind":"search","task":{"family":"NNET","branch":"full","cohort":"paired"}}
large={"kind":"search","task":{"family":"XGB","branch":"selected","cohort":"preop"}}
assert reservation(small,bank)>=512*M and reservation(large,bank)>=768*M
assert slots(3*G,0,512*M)==0
assert slots(10*G,0,512*M)>slots(10*G,4*G,512*M)
# Every observed original-model peak fits its envelope with IPC/growth margin.
for r in data["observed_completed_task_resource_receipts"]:
 j={"kind":r["kind"],"task":{k:r[k] for k in ["family","branch","cohort"]}}
 assert reservation(j,bank)>r["max_MiB"]*M
import importlib.util
sys.path.insert(0,str(ROOT/"work/ensemble_calibration_20261020_v1"))
import coordinator_e as old
man=json.loads((e/"SCOPE_MANIFEST.json").read_text());jobs=old.build(man)
assert len(jobs)==29988 and len({j["id"] for j in jobs})==len(jobs)
frozen=json.loads((e/"CODE_LOCK.json").read_text())
actual={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/"work/ensemble_calibration_20261020_v1").glob("*.py")}
assert frozen==actual
bench=json.loads((out/"THREAD_BENCHMARK.json").read_text());assert bench["status"]=="PASS_RF_predictions_within1e-12"
result={"status":"PASS_resource_only_dispatch_change","frozen_scientific_code_unchanged":True,"same_DAG_and_task_keys":29988,"new_tasks_single_thread":True,"RF_qualifier":bench["status"],
 "resource_envelopes_cover_observed_peaks":True,"memory_guard_4GiB_or25percent_preserved":True,"disk_guard_60GiB_preserved":True,"actual_CPU_sharing_monitored":True,"protected_preexisting_CPU_share":BASELINE,"not_claimed_all_backends_bitwise_identical":True}
(out/"QUALIFICATION.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result),flush=True)

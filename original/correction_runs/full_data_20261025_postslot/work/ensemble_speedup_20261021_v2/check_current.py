"""Verify speedup source/owner, then unchanged E monitor."""
from pathlib import Path
import json,hashlib,subprocess,sys,os,time
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
AUDIT=ROOT/"outputs/ensemble_speedup_20261021_v2";E=ROOT/"outputs/ensemble_calibration_20261020_v1"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
expected=json.loads((AUDIT/"SPEEDUP_CODE_LOCK.json").read_text())
assert expected=={p.name:sha(p) for p in HERE.glob("*.py")},"Speedup source lock mismatch"
h=json.loads((AUDIT/"HANDOFF_STATE.json").read_text())
if h["state"]=="draining_existing_owned_workers":
 print(json.dumps({"state":h["state"],"live_children":h.get("live_children"),"needs_action":False,"owned_handoff_guard":True,"source_verified":True}));sys.exit(0)
s=json.loads((E/"status_e.json").read_text())
if s["state"]=="verifying_existing_checkpoints":
 launch=json.loads((AUDIT/"LAUNCH_FAST.json").read_text())
 stat=Path("/proc")/str(launch["pid"])/"stat";assert stat.exists() and stat.read_text().split(") ",1)[1].split()[19]==launch["start_ticks"]
 print(json.dumps({"state":s["state"],"pid":launch["pid"],"source_verified":True,"needs_action":time.time()-s["updated"]>600}));sys.exit(0)
subprocess.run([str(ROOT/"envs/prediction_gpu/bin/python"),"-B",str(ROOT/"work/ensemble_calibration_20261020_v1/check_e.py")],cwd=ROOT,check=True)
print(json.dumps({"speedup_policy":json.loads((AUDIT/"live_resources.json").read_text()) if (AUDIT/"live_resources.json").exists() else None,"source_verified":True}))

"""Current-model four-issue calculations with original numerical kernels."""
from pathlib import Path
import os
import sys
import json
import pickle
import time
import fcntl
import traceback
import importlib.util
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import engine as e
import locked_current_runtime as current
import numpy as np
import pandas as pd
import joblib

ORIGINAL=e.SOURCE/"work/process_resolution_current_20261029_v1"
sys.path.insert(0,str(ORIGINAL))
spec=importlib.util.spec_from_file_location("original_four_issue_kernel",ORIGINAL/"analysis_core.py")
native=importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
OUT=e.OUT/"targeted_current_v1"
CONTRACT=e.ROOT/"TARGETED_CURRENT_LOCK_V1.json"

def read(path):
    return json.loads(Path(path).read_text())

def prepare():
    receipt=read(e.SOURCE/"outputs/process_resolution_20261025_v1/INPUT_ACCEPTANCE.json")
    original_pickle=ORIGINAL/"PRIVATE_INPUTS.pkl"
    assert e.sha(original_pickle)==receipt["prepared_pickle_sha256"]
    with original_pickle.open("rb") as stream:
        original=pickle.load(stream)
    contexts=read(e.OUT/"evaluation_augmented_v2/CONTEXTS.json")
    policy_receipt=read(e.OUT/"policy_current_v1/SOURCE_POLICY_LOCK_ACCEPTANCE.json")
    records=[]
    data={}
    weights={}
    for context_name,dataset in original.items():
        if context_name.startswith("INSPIRE"):
            continue
        context=next(row for row in contexts if row["context"]==context_name)
        frame=pd.read_csv(context["data"],dtype={"group_hash":str,"excel_row":str},float_precision="round_trip")
        frame=frame.set_index("excel_row").loc[dataset["meta"].excel_row]
        np.testing.assert_array_equal(frame.y.to_numpy(),dataset["meta"].y.to_numpy())
        np.testing.assert_array_equal(frame.group_hash.to_numpy(dtype=str),
                                       dataset["meta"].group_hash.to_numpy(dtype=str))
        line,cohort=context_name.split("_")
        if cohort=="preop":
            old_name=next(name for name in dataset["pred"] if name.startswith("preop_compact_"))
            path,lock,_,_,_=current.load(line)
            new_name="preop_compact_champion_"+lock["family"]
            del dataset["pred"][old_name]
            del dataset["cal_routes"][old_name]
            probability=frame.new_RF_RFE_oneSE.to_numpy()
            dataset["pred"][new_name]=probability
            dataset["cal_routes"][new_name]={"id":new_name,"thresholds":lock["training_thresholds"],
                                             "manifest_path":str(path)}
            dataset["alt"][("preop","compact","matched_control")]=probability.copy()
            dataset["alt"][("preop","compact","omit_ALT")]=probability.copy()
            upgraded=next(name for name in dataset["pred"] if name.startswith("preop_full_"))
            policies={}
            for ref in policy_receipt["policies"]:
                assert e.sha(ref["path"])==ref["sha256"]
                manifest=read(ref["path"]);identity=manifest["identity"]
                if identity["line"]!=line:
                    continue
                name=f"policy_{identity['upgrade_fraction']}_{identity['mode']}_{identity['kind']}"
                policies[name]={"lock":manifest,"calibrator_path":manifest["calibrator"]["path"],
                                "base":new_name,"upgrade":upgraded}
            assert len(policies)==6
            dataset["policies"]=policies
            records.append({"context":context_name,"new_primary":new_name,
                            "input_count":lock["actual_input_count"],
                            "ALT_scope":"Final inference invariant; full noALT selection rerun not claimed",
                            "historical_selected_comparator":"Original valid selected27/24 retained as explicitly historical support"})
        data[context_name]=dataset
        meta=dataset["meta"]
        draws=native.weights_for(meta)
        expected=read(e.SOURCE/"outputs/formal_evaluation_20261023_v1"/context_name/"EVALUATION.json")["receipt"]["resample_weight_sha256"]
        actual=__import__("hashlib").sha256(draws.astype("<i8").tobytes()).hexdigest()
        assert actual==expected
        weights[context_name]=draws
        if "nonoverlap_mask" in dataset:
            kept=meta.loc[dataset["nonoverlap_mask"]].reset_index(drop=True)
            weights[context_name+"__nonoverlap"]=native.weights_for(kept)
    with (OUT/"PRIVATE_INPUTS.pkl").open("wb") as stream:
        pickle.dump(data,stream,protocol=5)
    np.savez_compressed(OUT/"WEIGHTS_PRIVATE.npz",**weights)
    e.atomic(OUT/"INPUT_ACCEPTANCE.json",{
        "status":"PASS_CURRENT_PREDICTIONS_POLICY_LOCKS_AND_ORIGINAL_PATIENT_FOLDS",
        "original_pickle_sha256":e.sha(original_pickle),
        "current_pickle_sha256":e.sha(OUT/"PRIVATE_INPUTS.pkl"),
        "weights_sha256":e.sha(OUT/"WEIGHTS_PRIVATE.npz"),
        "replacement_records":records,"datasets":{name:{
            "n":len(ds["meta"]),"events":int(ds["meta"].y.sum()),
            "groups":ds["meta"].group_hash.nunique(),
            "nonoverlap_n":int(ds["nonoverlap_mask"].sum()) if "nonoverlap_mask" in ds else None,
        } for name,ds in data.items()},
        "bootstrap":"Original2000hospital-patient draws seed20261017, exact formal stream hashes verified; kept-subset resampling original method",
        "target_MAP":"Original3fold patient crossfitting and priors; uses other target folds outcomes, posterior adaptation",
        "public_six_model_context_used":False,
    })

def initialize():
    contract=read(CONTRACT)
    for path,digest in contract["code_sha256"].items():
        assert e.sha(path)==digest
    acceptance=read(OUT/"INPUT_ACCEPTANCE.json")
    assert e.sha(OUT/"PRIVATE_INPUTS.pkl")==acceptance["current_pickle_sha256"]
    assert e.sha(OUT/"WEIGHTS_PRIVATE.npz")==acceptance["weights_sha256"]
    with (OUT/"PRIVATE_INPUTS.pkl").open("rb") as stream:
        native.DATA=pickle.load(stream)
    source=np.load(OUT/"WEIGHTS_PRIVATE.npz",allow_pickle=False)
    native.BOOTS={key:source[key] for key in source.files}
    for array in native.BOOTS.values():
        array.setflags(write=False)
    for dataset in native.DATA.values():
        for policy in dataset["policies"].values():
            reference=policy["lock"]["calibrator"]
            assert e.sha(reference["path"])==reference["sha256"]
            policy["calibrator"]=joblib.load(reference["path"])

def tasks():
    result=[]
    for context,dataset in native.DATA.items():
        specifications=[("alt","")]+[("cal",name) for name in dataset["cal_routes"]]
        if "nonoverlap_mask" in dataset:
            specifications.append(("nonoverlap",""))
        specifications.append(("random",""))
        for kind,name in specifications:
            for start in range(0,2000,50):
                result.append((kind,context,name,start,min(start+50,2000)))
    return result

def calculate(task):
    signature={"contract":e.sha(CONTRACT),"inputs":e.sha(OUT/"INPUT_ACCEPTANCE.json"),
               "task":list(task)}
    target=OUT/"chunks"/e.digest(signature)[:24]
    target.mkdir(parents=True,exist_ok=True)
    if e.qualified(target,signature):
        return str(target)
    value=native.task(task)
    native.save(target/"RESULT.json",value)
    e.atomic(target/"COMPLETE.json",{
        "signature":signature,"files":{"RESULT.json":e.sha(target/"RESULT.json")},
        "rows":len(value),"task":list(task),
    })
    return str(target)

def flatten(value):
    return {(contrast,metric):number for contrast,fields in value.items()
            for metric,number in fields.items()}

def aggregate(accepted):
    grouped={}
    random=[]
    for directory in accepted:
        receipt=read(Path(directory)/"COMPLETE.json")
        kind,context,name,start,stop=receipt["task"]
        value=read(Path(directory)/"RESULT.json")
        if kind=="random":
            random.extend(value)
            continue
        grouped.setdefault((kind,context,name),[]).append((start,value))
    rows=[]
    points={}
    for (kind,context,name),pieces in grouped.items():
        dataset=native.DATA[context]
        if kind=="alt":
            point=native.alt_scores(context,np.ones(len(dataset["meta"]),dtype=int))
        elif kind=="cal":
            point,details=native.cal_scores(context,name,np.ones(len(dataset["meta"]),dtype=int),True)
            native.save(OUT/"point_details"/(context+"_"+name+".json"),details)
        else:
            point=native.nonoverlap_scores(context,np.ones(int(dataset["nonoverlap_mask"].sum()),dtype=int))
        values=[]
        for start,piece in sorted(pieces):
            assert start==len(values)
            values.extend(piece)
        assert len(values)==2000
        flat=[flatten(value) for value in values]
        point_flat=flatten(point)
        for (contrast,metric),estimate in point_flat.items():
            samples=np.array([value.get((contrast,metric),np.nan) for value in flat],dtype=float)
            finite=samples[np.isfinite(samples)]
            lower,upper=np.quantile(finite,[.025,.975]) if len(finite) else [np.nan,np.nan]
            rows.append({"analysis":kind,"context":context,"route":name,
                         "contrast":contrast,"metric":metric,
                         "estimate":estimate,"lower95":lower,"upper95":upper,
                         "valid_replicates":len(finite),"requested_replicates":2000})
        points["|".join([kind,context,name])]=native.clean(point)
    pd.DataFrame(rows).to_csv(OUT/"FOUR_ISSUE_RESULTS.csv",index=False)
    pd.DataFrame(random).to_csv(OUT/"RANDOM_ALLOCATION_DRAWS.csv",index=False)
    native.save(OUT/"POINT_ESTIMATES.json",points)
    summary=[]
    random_frame=pd.DataFrame(random)
    for (context,fraction),data in random_frame.groupby(["context","upgrade_fraction"]):
        assert len(data)==2000
        dataset=native.DATA[context]
        key=f"policy_{fraction}_capacity_selective"
        item=dataset["policies"][key];meta=dataset["meta"]
        raw,calibrated,mask=native.es.route(
            item,dataset["pred"][item["base"]],dataset["pred"][item["upgrade"]],
            meta.group_hash.to_numpy(),meta.excel_row.to_numpy())
        selected=native.metrics(meta.y.to_numpy(dtype=int),calibrated,
                                meta.group_hash.to_numpy(),meta.excel_row.to_numpy())
        for budget in [10,20]:
            field=f"capacity{budget}_captured_per1000"
            draws=data[field].to_numpy()
            lower,upper=np.quantile(draws,[.025,.975])
            summary.append({"context":context,"upgrade_fraction":fraction,"budget_percent":budget,
                            "selective_fixed_capture_per1000":selected[field],
                            "random_mean_capture_per1000":float(draws.mean()),
                            "random_allocation_p2_5":float(lower),"random_allocation_p97_5":float(upper),
                            "conditional_allocation_draws":2000,
                            "fraction_random_strictly_below_selective":float(np.mean(draws<selected[field])),
                            "scope":"Conditional allocation distribution, no patient confidence interval or P value"})
    pd.DataFrame(summary).to_csv(OUT/"RANDOM_ALLOCATION_SUMMARY.csv",index=False)
    e.atomic(OUT/"NUMERICAL_ACCEPTANCE.json",{
        "status":"PASS_CURRENT_FOUR_ISSUE_CALCULATIONS_INDEPENDENT_REVIEW_REQUIRED",
        "input_acceptance_sha256":e.sha(OUT/"INPUT_ACCEPTANCE.json"),
        "contract_sha256":e.sha(CONTRACT),"blocks":len(accepted),
        "old_nine_predictions_or_policies_carried_forward":False,
        "original_valid_paired27to38_and_other_selected_support_retained":True,
        "ALT_primary_final_inference_only":"NoALT source-selection rerun not claimed",
        "target_local_updates_independent_validation":False,
        "negative_calibration_slopes_flipped":False,
        "files":{path.name:e.sha(path) for path in OUT.glob("*.csv")},
    })

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"RUN.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/"INPUT_ACCEPTANCE.json").exists():
            prepare()
        initialize()
        all_tasks=tasks()
        e.atomic(OUT/"RUN_MANIFEST.json",{"tasks":[list(task) for task in all_tasks],
                                         "contract_sha256":e.sha(CONTRACT)})
        if "--pilot" in sys.argv:
            pilot=[]
            for kind,context in [("alt","geography_preop"),("cal","geography_preop"),
                                 ("nonoverlap","temporal_preop"),("random","geography_preop")]:
                task=next(task for task in all_tasks if task[0]==kind and task[1]==context)
                pilot.append(calculate(task))
            e.atomic(OUT/"PILOT_ACCEPTANCE.json",{
                "status":"PASS_FOUR_ACTUAL_FIRST50_BLOCKS_REUSED",
                "completed":pilot,"contract_sha256":e.sha(CONTRACT)})
            return
        assert read(OUT/"PILOT_ACCEPTANCE.json")["status"].startswith("PASS")
        snapshot=e.legacy.resource_snapshot();available=int(snapshot["available_bytes"])
        headroom=max(4*1024**3,int(.25*available))
        workers=min(len(os.sched_getaffinity(0)),
                    max(1,(available-headroom-2*1024**3)//(512*1024**2)))
        assert available-headroom>=4*1024**3
        e.atomic(OUT/"OWNER.json",{"pid":os.getpid(),"unit":os.environ.get("AKI_UNIT_NAME"),
                                  "workers":int(workers),"resources":snapshot,"time":time.time()})
        accepted=[]
        with ProcessPoolExecutor(max_workers=int(workers),mp_context=mp.get_context("spawn"),
                                 initializer=initialize) as pool:
            for future in as_completed([pool.submit(calculate,task) for task in all_tasks]):
                accepted.append(future.result())
                e.atomic(OUT/"STATUS.json",{"phase":"CURRENT_FOUR_ISSUE_BOOTSTRAP",
                                            "accepted":len(accepted),"total":len(all_tasks)})
        aggregate(accepted)
        e.atomic(OUT/"STATUS.json",{"phase":"NUMERICAL_COMPLETE_INDEPENDENT_SCIENTIFIC_REVIEW_PENDING"})

if __name__=="__main__":
    try:
        main()
    except Exception:
        e.atomic(OUT/"FAILURE.json",{"traceback":traceback.format_exc(),"time":time.time()})
        raise


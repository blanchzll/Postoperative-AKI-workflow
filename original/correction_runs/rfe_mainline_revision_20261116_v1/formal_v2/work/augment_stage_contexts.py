
"""Add the whole-preop-development27 carryforward on the exact paired cohort."""
from pathlib import Path
import sys,json,time,os
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import engine as e
import evaluate_models as native
import statistics_core as stats

SOURCE=e.OUT/"evaluation"
OUT=e.OUT/"evaluation_augmented_v2"

def block(task):
    native.OUT=OUT
    return native.sample_block(task)

def main():
    original=json.loads((SOURCE/"EVALUATION_ACCEPTANCE.json").read_text())
    for name,h in original["files"].items():
        assert e.sha(SOURCE/name)==h
    contexts=json.loads((SOURCE/"CONTEXTS.json").read_text())
    additions=[]
    reused=[]
    for context in contexts:
        name=context["context"]
        folder=OUT/"contexts"/name;folder.mkdir(parents=True,exist_ok=True)
        if name.endswith("_paired"):
            line=name.split("_")[0]
            frame=pd.read_csv(context["data"],dtype={"group_hash":str},float_precision="round_trip")
            entry=native.old_reference(line,"preop","preop","full","reference_main27_carryforward")
            raw_entry={**entry,"name":entry["name"]+"__raw","probability_column":"prob_raw","thresholds":{}}
            old_columns=frame.columns.tolist()
            augmented=native.bind_entries(frame,[entry,raw_entry])
            pd.testing.assert_frame_equal(augmented[old_columns],frame,check_exact=True)
            datafile=folder/"PRIVATE_DATA.csv";augmented.to_csv(datafile,index=False)
            context={**context,"data":str(datafile),"data_sha256":e.sha(datafile),"models":context["models"]+[entry,raw_entry]}
            additions.extend((context,model,start,min(2000,start+50)) for model in [entry,raw_entry] for start in range(0,2000,50))
        for entry in context["models"]:
            if entry["name"].startswith("reference_main27_carryforward"):
                continue
            source=SOURCE/"samples"/name/entry["name"]
            target=OUT/"samples"/name/entry["name"]
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():target.symlink_to(source,target_is_directory=True)
            assert source.is_dir()
            reused.append({"context":name,"model":entry["name"],"original_samples":str(source),
                "proof":"Exact case IDs, y/groups, original2000weights and this model probability column unchanged. Only other model columns were appended."})
        path=folder/"INPUTS.json";e.atomic(path,context)
    # Replace paired contexts in the complete list with their augmented records.
    allcontexts=[]
    for old in contexts:
        p=OUT/"contexts"/old["context"]/"INPUTS.json"
        allcontexts.append(json.loads(p.read_text()))
    e.atomic(OUT/"CONTEXTS.json",allcontexts)
    e.atomic(OUT/"REUSED_CURRENT_METRIC_BLOCKS.json",reused)
    snap=e.legacy.resource_snapshot();reserve=max(4*1024**3,int(.25*snap["available_bytes"]))
    workers=min(snap["effective_cpu"],max(1,(snap["available_bytes"]-reserve-1024**3)//(512*1024**2)))
    done=0
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as pool:
        futures=[pool.submit(block,t) for t in additions]
        for future in as_completed(futures):
            future.result();done+=1
            if done%10==0:e.atomic(OUT/"STATUS.json",{"phase":"CARRYFORWARD27_PAIRED_FUNCTIONS","accepted":done,"total":len(additions)})
    native.OUT=OUT
    native.aggregate(allcontexts)
    for filename,keys in [("POINT_ESTIMATES.csv",["context","model"]),("INTERVALS.csv",["context","model","metric"]),("PAIRED_DIFFERENCES.csv",["context","model","metric"])]:
        a=pd.read_csv(SOURCE/filename,float_precision="round_trip").set_index(keys)
        b=pd.read_csv(OUT/filename,float_precision="round_trip").set_index(keys)
        shared=a.index.intersection(b.index)
        old=a.loc[shared];new=b.loc[shared,a.columns]
        pd.testing.assert_frame_equal(old,new,check_exact=True)
    e.atomic(OUT/"AUGMENTATION_ACCEPTANCE.json",{
        "status":"PASS_MAIN27_CARRYFORWARD_ADDED_AND_ORIGINAL_CURRENT_RESULTS_IDENTICAL",
        "source_acceptance_sha256":e.sha(SOURCE/"EVALUATION_ACCEPTANCE.json"),
        "new_model_fits":0,"new_parameter_choices":0,"new_reference_model_contexts":4,
        "new_bootstrap_function_blocks":len(additions),"reused_current_model_contexts":len(reused),
        "training_populations":"New compact and main27 trained whole-preop development; endop38 trained paired development. Original paired27/endop38 comparison separately retained.",
        "direct_compact_to38_comparison_present":True,
        "files":{name:e.sha(OUT/name) for name in ["POINT_ESTIMATES.csv","INTERVALS.csv","PAIRED_DIFFERENCES.csv","CONTEXTS.json"]}
    })
    e.atomic(e.ROOT.parent/"LATEST_EVALUATION.json",{"root":str(OUT),"acceptance":str(OUT/"AUGMENTATION_ACCEPTANCE.json"),"sha256":e.sha(OUT/"AUGMENTATION_ACCEPTANCE.json")})
    e.atomic(OUT/"STATUS.json",{"phase":"AUGMENTED_NUMERICAL_RESULTS_COMPLETE_SCIENTIFIC_REVIEW_PENDING"})
    print("AUGMENTED_NUMERICAL_RESULTS_COMPLETE",flush=True)
if __name__=="__main__":
    try:main()
    except Exception:
        import traceback
        e.atomic(OUT/"FAILURE.json",{"traceback":traceback.format_exc(),"time":time.time()})
        raise


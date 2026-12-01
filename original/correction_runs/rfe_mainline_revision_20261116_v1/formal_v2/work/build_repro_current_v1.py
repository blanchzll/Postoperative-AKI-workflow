"""Finite versioned analysis archives and clean stored-result/calculator replay."""
from pathlib import Path
import sys
import os
import ast
import json
import zipfile
import shutil
import subprocess
import time
import traceback
import importlib.metadata
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import engine as e

OUT=e.OUT/'repro_current_v1'
N=e.ROOT.parent

REPLAY='''from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from independent_math import reconstruct
ROOT=Path(sys.argv[1])

def task(item):
    context,model=item
    directory=ROOT/'numeric'/context['context']
    data=pd.read_csv(directory/'PRIVATE_DATA.csv',dtype={'group_hash':str,'excel_row':str},float_precision='round_trip')
    weights=np.load(directory/'WEIGHTS_PRIVATE.npz')['weights']
    with np.load(directory/(model['name']+'.npz')) as payload:
        fields=payload['fields'].tolist()
        samples=payload['samples']
    checks=0
    maximum=0.
    for rep,weight in enumerate(weights):
        values=reconstruct(data.y,data[model['name']],data.group_hash,data.excel_row,weight,model.get('rank_only',False))
        for field,value in values.items():
            if field not in fields:continue
            observed=samples[rep,fields.index(field)]
            np.testing.assert_allclose(value,observed,rtol=0,atol=1e-10,equal_nan=True)
            if np.isfinite(value):maximum=max(maximum,abs(value-observed))
            checks+=1
    return {'context':context['context'],'model':model['name'],'checks':checks,'max_error':maximum}

if __name__=='__main__':
    contexts=json.loads((ROOT/'REPLAY_CONTEXTS.json').read_text())
    jobs=[(context,model) for context in contexts for model in context['models']]
    with ProcessPoolExecutor(max_workers=12) as workers:results=list(workers.map(task,jobs))
    report={'status':'PASS_CLEAN_EXTRACTED_NUMERIC_REPLAY','model_contexts':len(results),'scalar_checks':sum(r['checks'] for r in results),'maximum_absolute_error':max(r['max_error'] for r in results)}
    (ROOT/'CLEAN_REPLAY_ACCEPTANCE.json').write_text(json.dumps(report,indent=2)+'\\n')
    print(json.dumps(report))
'''

def add(files,source,target):
    source=Path(source)
    assert source.is_file(),source
    if target in files:assert files[target]==source
    files[target]=source

def archive(destination,files):
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as bundle:
        for name,source in sorted(files.items()):
            compression=zipfile.ZIP_STORED if source.suffix in ['.npz','.joblib','.png','.pdf'] else zipfile.ZIP_DEFLATED
            bundle.write(source,name,compress_type=compression)
    with zipfile.ZipFile(destination) as bundle:assert bundle.testzip() is None
    return {'path':str(destination),'sha256':e.sha(destination),'bytes':destination.stat().st_size,'members':len(files)}

def main():
    OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
    common={}
    for path in sorted((e.ROOT/'work').glob('*.py')):
        add(common,path,'formal_v2/work/'+path.name)
    for name in ['PROTOCOL_LOCK.json','DOWNSTREAM_PROTOCOL_LOCK.json','DEPENDENT_ANALYSES_ANNEX_V1.json','RESOURCE_FINAL_LOCK_V3.json']:
        add(common,e.ROOT/name,'formal_v2/'+name)
    for folder in ['evaluation_augmented_v2','public_current_v1','resource_final_v3','choice_consistency_current_v1','loss_margin_current_v1','conditional_stability_current_v1','targeted_current_v1','clinical_current_v1','hard_outcomes_current_v1','dependent_evaluations_current_v1','scenarios_current_v1','recorded_windows_current_v1']:
        directory=e.OUT/folder
        for path in directory.glob('*.csv'):
            if any(key in path.name.upper() for key in ['PRIVATE','PREDICTION','DRAWS','SAMPLES']):continue
            add(common,path,'aggregate/'+folder+'/'+path.name)
        for path in (directory/'results').glob('*.csv'):
            if 'PRIVATE' not in path.name.upper():add(common,path,'aggregate/'+folder+'/results/'+path.name)
        for line in ['geography','temporal']:
            if folder=='scenarios_current_v1':
                for path in (directory/line).glob('*.csv'):add(common,path,'aggregate/'+folder+'/'+line+'/'+path.name)
    for path in (e.OUT/'scientific_review_current_v1').glob('*'):
        if path.suffix in ['.csv','.md','.json']:add(common,path,'review/'+path.name)
    for name in ['index.html','engine.py','input_validation.py','cli.py','web.py','catalog.json','VERSION.json']:
        add(common,e.OUT/'calculator_current_v1/app'/name,'formal_v2/outputs/calculator_current_v1/app/'+name)
    for path in (e.OUT/'calculator_current_v1/app/runtime').glob('*.py'):
        add(common,path,'formal_v2/outputs/calculator_current_v1/app/runtime/'+path.name)
    versions={'python':sys.version,'interpreter':sys.executable,'packages':{}}
    for name in ['numpy','pandas','scipy','scikit-learn','joblib','statsmodels','xgboost','matplotlib']:
        versions['packages'][name]=importlib.metadata.version(name)
    e.atomic(OUT/'ENVIRONMENT.json',versions)
    add(common,OUT/'ENVIRONMENT.json','ENVIRONMENT.json')
    readme='''# Current AKI analysis reproduction materials

This archive records the locked7/2-mainline code, aggregate results and analysis review. The private companion includes clinical release tables, anonymized record/patient keys, bootstrap weights, stored candidate outputs and trained imputer/model states. Keep that companion restricted to authorized investigators.

The original t630 logical project root and exact interpreter are recorded in ENVIRONMENT.json. Full source-development refitting has frozen code, seeds, fold definitions and source-anchored dependency references. Valid completed fits were preserved. Clean replay reconstructs stored2000-draw key metrics and relocated frozen calculator inference. The preserved development code, source roots, folds and accepted fit traces support source-development reproduction.

In the private extracted directory run the recorded interpreter with REPRO_CHECK.py and the extraction root as its positional argument. For the calculator, run formal_v2/outputs/calculator_current_v1/app/cli.py with --project-root pointing to the extracted formal_v2 directory. The same root option applies to web.py.

Read the analysis handoff and CURRENT_DEPENDENCY_DISPOSITION.csv at the current original run entrypoint for the final scope and scientific conclusion disposition. Manuscript and clinical deployment decisions belong to their respective owners.
'''
    (OUT/'README.md').write_text(readme);add(common,OUT/'README.md','README.md')
    # Preserve native dependencies used by the current wrappers and imported factories.
    native_paths=set()
    def visit(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if isinstance(key,str) and key.endswith(".py") and key.startswith(str(e.SOURCE.parents[1])):
                    native_paths.add(Path(key))
                visit(item)
        elif isinstance(value,list):
            for item in value:visit(item)
        elif isinstance(value,str) and value.endswith(".py") and value.startswith(str(e.SOURCE.parents[1])):
            native_paths.add(Path(value))
    for contract_path in e.ROOT.glob("*.json"):
        visit(json.loads(contract_path.read_text()))
    for module in [e.legacy,e.models]:
        native_paths.add(Path(module.__file__))
    for source in sorted(native_paths):
        if source.is_file() and not source.is_relative_to(e.ROOT):
            add(common,source,"reference_code/"+str(source.relative_to(e.SOURCE.parents[1])))
    private=dict(common)
    for path in (e.ROOT/'inputs').rglob('*.json'):add(private,path,'formal_v2/inputs/'+str(path.relative_to(e.ROOT/'inputs')))
    for path in (e.OUT/'candidates').glob('*/*/*/*/RESULT.json'):
        for name in ['RESULT.json','PREDICTIONS.npz','COMPLETE.json']:
            add(private,path.parent/name,'formal_v2/outputs/'+str((path.parent/name).relative_to(e.OUT)))
    locks=list((e.OUT/'post_development/locked_models').glob('*/*/*/MODEL_LOCK.json'))
    assert len(locks)==12
    for path in locks:
        add(private,path,'formal_v2/'+str(path.relative_to(e.ROOT)))
        manifest=json.loads(path.read_text())
        for key in ['raw_bundle','calibrator']:
            source=Path(manifest[key]['path']);assert e.sha(source)==manifest[key]['sha256']
            add(private,source,'formal_v2/'+str(source.relative_to(e.ROOT)))
    for path in (e.SOURCE/'outputs/v4_development_inputs_20261018').glob('*.csv'):
        add(private,path,'source_release/'+path.name)
    add(private,e.SOURCE/'outputs/v4_development_inputs_20261018/SOURCE_LOCK.json','source_release/SOURCE_LOCK.json')
    contexts=[]
    for name in ['evaluation_augmented_v2','public_current_v1']:
        root=e.OUT/name
        for context in json.loads((root/'CONTEXTS.json').read_text()):
            contexts.append(context)
            target='numeric/'+context['context']+'/'
            add(private,context['data'],target+'PRIVATE_DATA.csv')
            add(private,context['weights'],target+'WEIGHTS_PRIVATE.npz')
            for model in context['models']:
                add(private,root/'metric_samples'/context['context']/(model['name']+'.npz'),target+model['name']+'.npz')
    e.atomic(OUT/'REPLAY_CONTEXTS.json',contexts);add(private,OUT/'REPLAY_CONTEXTS.json','REPLAY_CONTEXTS.json')
    source=e.ROOT/'work/independent_metrics_current_v1.py'
    node=next(node for node in ast.parse(source.read_text()).body if isinstance(node,ast.FunctionDef) and node.name=='reconstruct')
    (OUT/'independent_math.py').write_text('import numpy as np\n'+ast.get_source_segment(source.read_text(),node)+'\n')
    (OUT/'REPRO_CHECK.py').write_text(REPLAY)
    add(private,OUT/'independent_math.py','independent_math.py');add(private,OUT/'REPRO_CHECK.py','REPRO_CHECK.py')
    total=sum(path.stat().st_size for path in private.values())
    disk=shutil.disk_usage(OUT)
    assert disk.free>max(4*2**30,3*total),('Insufficient verified extraction/archive space',total,disk.free)
    e.atomic(OUT/'STORAGE_ADMISSION.json',{'source_bytes':total,'free_bytes':disk.free,'maximum_new_peak_budget':3*total,'output_resolved':str(OUT.resolve())})
    e.atomic(OUT/'AGGREGATE_MEMBERS.json',{name:e.sha(path) for name,path in common.items()})
    e.atomic(OUT/'PRIVATE_MEMBERS.json',{name:e.sha(path) for name,path in private.items()})
    common_info=archive(OUT/'aggregate_review_package.zip',common)
    private_info=archive(OUT/'private_reproduction_package.zip',private)
    scratch=OUT/'clean_replay'
    assert not scratch.exists(),'Existing clean replay requires inspection'
    scratch.mkdir(mode=0o700)
    with zipfile.ZipFile(OUT/'private_reproduction_package.zip') as bundle:bundle.extractall(scratch)
    for name,digest in json.loads((OUT/'PRIVATE_MEMBERS.json').read_text()).items():assert e.sha(scratch/name)==digest
    replay=subprocess.run([sys.executable,'-B',str(scratch/'REPRO_CHECK.py'),str(scratch)],capture_output=True,text=True,timeout=1800)
    (OUT/'CLEAN_REPLAY.log').write_text(replay.stdout+replay.stderr)
    assert replay.returncode==0,replay.stderr[-2000:]
    numeric=json.loads((scratch/'CLEAN_REPLAY_ACCEPTANCE.json').read_text());e.atomic(OUT/'CLEAN_REPLAY_ACCEPTANCE.json',numeric)
    catalog=json.loads((scratch/'formal_v2/outputs/calculator_current_v1/app/catalog.json').read_text());calculator=[]
    values={'Age':65,'PreopHospitalDays':2,'BMI':22.49,'PreopAlb':40,'PreopBUN':5.5,'PreopCr':80,'PreopGlucose':5.6}
    for route,item in catalog.items():
        payload={'route':route,'records':[dict(case_key='DEMO_case_001',**{field['name']:values[field['name']] for field in item['fields']})],'units':{field['name']:field['unit'] for field in item['fields'] if field.get('unit')}}
        run=subprocess.run([sys.executable,'-B',str(scratch/'formal_v2/outputs/calculator_current_v1/app/cli.py'),'--project-root',str(scratch/'formal_v2')],input=json.dumps(payload),capture_output=True,text=True,timeout=60)
        assert run.returncode==0,run.stderr
        response=json.loads(run.stdout);expected=json.loads((e.OUT/'calculator_current_v1/STANDALONE_CLI_ACCEPTANCE.json').read_text())['reports'];original=next(item for item in expected if item['route']==route)['response']['predictions'][0]['risk'];error=abs(response['predictions'][0]['risk']-original);assert error<1e-12
        calculator.append({'route':route,'maximum_error':error,'relocated_states_used':True})
    e.atomic(OUT/'PACKAGE_ACCEPTANCE.json',{'status':'PASS_CURRENT_ANALYSIS_ARCHIVES_CRC_HASH_CLEAN_METRICS_AND_RELOCATED_CALCULATOR','aggregate':common_info,'private':private_info,'clean_metric_replay':numeric,'relocated_calculator':calculator,'full_development_refit_reexecuted':False,'private_contains_training_and_patient_information':True,'original_files_or_service_entries_modified':False,'code_sha256':e.sha(__file__)})
    shutil.rmtree(scratch)
    e.atomic(OUT/'SCRATCH_CLOSURE.json',{'clean_extraction_verified_then_removed':True,'archives_retained':True,'owned_child_processes_exited':True})

if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(parents=True,exist_ok=True)
        e.atomic(OUT/'FAILURE.json',{'traceback':traceback.format_exc()})
        raise

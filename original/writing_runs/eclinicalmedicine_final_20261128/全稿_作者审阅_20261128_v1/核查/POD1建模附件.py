from pathlib import Path
import csv,io,json,hashlib,re
from zipfile import ZipFile,ZIP_DEFLATED
from collections import Counter
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
out=Path(__file__).resolve().parents[1]; root=out.parents[2]
post=root/'correction_runs/full_data_20261025_postslot'; O=post/'outputs'; W=post/'work'
fit=O/'pod1_corrected_fixed_update_20261024_v1'; ev=O/'pod1_corrected_evaluation_20261024_v1'; dev=O/'pod1_update_20261017'
def js(p):return json.loads(p.read_text())
def rows(p):return list(csv.DictReader(io.StringIO(p.read_text(encoding='utf-8-sig'))))
def digest(b):return hashlib.sha256(b).hexdigest()
def as_csv(data):
 s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(data[0]));w.writeheader();w.writerows(data);return s.getvalue().encode('utf-8-sig')
def scalar(x):
 if isinstance(x,str) and re.fullmatch(r'-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?',x):return float(x) if any(c in x for c in '.eE') else int(x)
 return x
def unfold(name):
 return [dict(partition=p.parent.name,**r) for p in sorted(ev.glob('*/'+name)) for r in rows(p)]
wb=Workbook(); wb.remove(wb.active)
def tab(name,data):
 assert data
 ws=wb.create_sheet(name); ws.append(list(data[0]))
 for row in data:ws.append([scalar(row[k]) for k in data[0]])
 ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
 for col in ws.iter_cols(min_row=1,max_row=1):
  c=col[0];c.font=Font(color='FFFFFF',bold=True);c.fill=PatternFill('solid',fgColor='00468B')
 for i,key in enumerate(data[0],1):
  width=max(len(key),max(len(str(r[key])) for r in data[:200]))
  ws.column_dimensions[get_column_letter(i)].width=min(68,max(14,width+2))
 return ws
guide=[
 ('时点与人群 / landmark','以 POD1 实际采血为起点。基线、POD1 及 POD2 或 POD3 均有测量；POD1 肌酐/基线 <1.5 且差值 <26.5 μmol/L。结局为 POD2 或 POD3 实测肌酐 ≥1.5 倍基线。日别记录无小时级时钟。'),
 ('主要比较 / primary contrast','全部符合条件手术比较 27 与 29 项岭逻辑回归的 Brier 差。相同术中资料人群另比较 27、38、40 项。五条路线均按后续肌酐结局专门训练。'),
 ('候选 / development','在地理与时间系列的开发集内按患者分组，以五个外折、三个内折比较候选参数，按内层合并折外预测的平均精确率（AP）选参。全体路线评价岭逻辑回归、随机森林、XGBoost 及其堆叠；配对路线预设岭逻辑回归。'),
 ('预处理 / fitting','地理系列用 CART、时间系列用贝叶斯插补，按训练划分拟合，5 轮、种子 42。诊断肌酐只用实测。最终参数依五外折内的选择众数，平局按候选标识字典序。'),
 ('校准 / calibration','校准用按患者分组的三折折外评分拟合逻辑校准器。堆叠的每个校准训练折内重新生成基学习器折外评分，用标准化和 L2 逻辑回归组合。'),
 ('读表 / metrics','固定名额表为预设岭逻辑回归，低 Brier 为好。全部留出、区间及配对差含其他候选；开发评价以固定配置为条件。两系列可能重合，不合并计数。'),
 ('区间 / uncertainty','院内按患者组配对重抽样 2,000 次，种子 20261017。使用既有评分，重复抽样时重建名单。各指标列出有效重复数。'),
 ('技术来源 / source','自建模型开发与评价资料.zip 收录构建代码、字段、候选与参数、开发折和冻结评价。逐折 AUROC、AP、Brier 从原校准评分重算，其余评价来自原汇总。')]
ws=tab('阅读顺序',[dict(topic=k,description=v) for k,v in guide])
ws.column_dimensions['B'].width=100
for cell in list(ws.columns)[1][1:]:cell.alignment=Alignment(wrap_text=True,vertical='center');ws.row_dimensions[cell.row].height=36
spec=js(fit/'FEATURE_SPECS.json')
fields=[dict(branch=k,variable=f,type=typ,levels='|'.join(v.get('cat_levels',{}).get(f,[]))) for k,v in spec.items() for typ in ('num','cat') for f in v[typ]]
assert [len(spec[k]['num'])+len(spec[k]['cat']) for k in spec]==[27,29,27,38,40]
tuning=[]
for f in sorted(dev.glob('*/development/*/*/*/tuning.json')):
 line,_,branch,outer,family,_=f.relative_to(dev).parts
 j=js(f)
 for entry in j.get('candidate_scores',[]):
  tuning.append(dict(line=line,branch=branch,outer=outer,family=family,candidate=entry['candidate'],inner_AP=entry['inner_AP'],selected=entry['candidate']==j['selected']))
assert len(tuning)==360 and sum(r['selected'] for r in tuning)==90
tab('内层候选参数选择',tuning)
tasks=js(fit/'TASKS.json')
config=[];fold=[];check={}
for i,t in enumerate(tasks):
 loc=fit/'tasks'/f'{i:03d}'; fn=loc/'PRIVATE_PREDICTIONS.csv'
 receipt=js(loc/'COMPLETE.json');assert digest(fn.read_bytes())==receipt['files'][fn.name]
 pr=rows(fn);y=[int(float(r['y'])) for r in pr];probs=[float(r['prob_calibrated']) for r in pr]
 ids={k:t[k] for k in ['line','branch','family','scope','role']}
 config.append(dict(task=i,**ids,train_n=len(t['train_rows']),test_n=len(y),parameters=json.dumps(t['parameters'],sort_keys=True),**js(loc/'THRESHOLDS.json')))
 rec=dict(**ids,n=len(y),events=sum(y),AUROC=(roc_auc_score(y,probs) if len(set(y))==2 else None),AP=(average_precision_score(y,probs) if sum(y) else None),Brier=brier_score_loss(y,probs))
 if t['role']=='final':check[(t['line']+('_matched' if t['branch'].startswith('matched') else '_all'),t['branch']+'__'+t['family'])]=rec
 else:fold.append(rec)
allpts=rows(ev/'ALL_POINT_ESTIMATES.csv');lr=rows(ev/'PRESPECIFIED_LR_POINTS.csv')
assert len(check)==len(allpts)==22 and len(config)==132 and len(fold)==110
for r in allpts:
 c=check[(r['context'],r['model'])]
 for k in ('n','events','AUROC','AP','Brier'): assert abs(float(r[k])-c[k])<1e-10
counts=[{k:r[k] for k in ('context','model','n','events','capacity20_reviewed_n','capacity20_captured_n','capacity20_missed_n','AUROC','AP','Brier')} for r in lr]
assert [int(r['capacity20_captured_n']) for r in counts[:6]]==[5,4,6,3,3,5]
for name,data in [('固定名额',counts),('配对差值',rows(ev/'KEY_PAIRED_DIFFERENCES.csv')),('入选与采样',rows(dev/'sampling_eligibility_by_hospital.csv')),('开发及留出划分',rows(fit/'PARTITION_COUNTS.csv')),('全部字段',fields),('逐项拟合参数',config),('开发逐折',fold),('开发汇总',unfold('CONDITIONAL_FIXED_CHOICE_INTERNAL_POINTS.csv')),('全部留出',allpts),('指标区间',unfold('INTERVALS.csv')),('全部配对区间',unfold('PAIRED_DIFFERENCES.csv')),('开发阈值下的计数',unfold('TRAINING_THRESHOLD_COUNTS.csv'))]:tab(name,data)
book=out/'附表_T19_POD1建模与评价.xlsx';wb.save(book); wb.close()
wb=load_workbook(book,read_only=True);assert wb['全部留出'].max_row==23; wb.close()
archive=out/'自建模型开发与评价资料.zip'
inventory=[]
with ZipFile(archive,'w',ZIP_DEFLATED) as z:
 def put(label,p,content=None,name=None):
  data=p.read_bytes() if content is None else content
  arc=label+'/'+(p.name if name is None else name)
  assert arc not in z.namelist(),arc
  z.writestr(arc,data)
  inventory.append(dict(file=arc,source=str(p.relative_to(root)),source_sha256=digest(p.read_bytes()),delivered_sha256=digest(data)))
 def group(label,d,files):
  for n in files.split():put(label,d/n)
 def scripts(label,d,files):group(label,d,files)
 group('POD1/design',fit,'FEATURE_SPECS.json EXECUTION_CONTRACT.json PARTITION_COUNTS.csv')
 protocol=js(dev/'protocol.json');protocol.pop('row983',None)
 put('POD1/design',dev/'protocol.json',json.dumps(protocol,indent=2,ensure_ascii=False).encode())
 put('POD1/development',fit/'TASKS.json',as_csv(config),'fixed_parameters_by_fit.csv')
 group('POD1/development',dev,'development_metrics.csv sampling_eligibility_by_hospital.csv')
 group('POD1/evaluation',ev,'ALL_POINT_ESTIMATES.csv PRESPECIFIED_LR_POINTS.csv KEY_PAIRED_DIFFERENCES.csv POD1_CURRENT_SOURCE_QC_ZH.md')
 for f in sorted(dev.glob('*/development/*/*/*/tuning.json')):
  j=js(f);keys=('selected','candidate_scores','fixed_bases','meta_C');put('POD1/tuning',f,json.dumps({k:j[k] for k in keys if k in j},indent=2).encode(),str(f.relative_to(dev)))
 for d in sorted(ev.glob('*_*')):
  if d.is_dir() and (d/'INTERVALS.csv').is_file():group('POD1/evaluation/'+d.name,d,'INTERVALS.csv PAIRED_DIFFERENCES.csv TRAINING_THRESHOLD_COUNTS.csv CONDITIONAL_FIXED_CHOICE_INTERNAL_POINTS.csv')
 scripts('POD1/code/development',W/dev.name,'prepare.py pipeline.py worker.py split_leakage_audit.py')
 scripts('POD1/code/fit',W/fit.name,'engine.py cache_identity.py prepare.py supervisor.py')
 scripts('POD1/code/evaluation',W/ev.name,'evaluate.py')
 scripts('POD1/code/evaluation',W/'formal_evaluation_20261023_v1','common.py evaluation_stats.py')
 scripts('POD1/code/source',W/'reanalysis_control','prepare_pod1_source.py secondary_pod1.py')
 scale=root/'correction_runs/input_scale_study_20261117_v1'
 group('input_scale',scale,'MANUSCRIPT_HANDOFF_ZH.md')
 index=scale/'REPRODUCIBILITY_INDEX.json';j=js(index)
 put('input_scale',index,json.dumps({k:j[k] for k in ['environment','scope','standalone_external_retraining_tested','integrity_replay']},indent=2).encode(),'environment_and_replay.json')
 group('input_scale/training',scale/'outputs','TRAINING_CANDIDATE_SCORES.csv TRAINING_SIZE_PATH.csv')
 group('input_scale/selection',scale/'outputs/selection_and_burden','FIELD_SOURCE_ENCODING_AVAILABILITY.csv ORIGINAL_SIZE_RULES.csv CONTEXT_SELECTED_FEATURES.csv INNER_TRAINING_SELECTED_FEATURES.csv HONEST_FIXED_K_SOURCE_OOF_METRICS.csv FAMILY_PARAMETER_SELECTION_FREQUENCY.csv FEATURE_STABILITY_BY_K.csv')
 group('input_scale/evaluation',scale/'outputs/evaluation','POINT_ESTIMATES.csv INTERVALS.csv PAIRED_DIFFERENCES.csv')
 scripts('input_scale/code',scale/'work','prepare.py fit_scale.py evaluate_scale.py continue_scale_v2.py')
 rfe=root/'correction_runs/rfe_mainline_revision_20261116_v1';rf=rfe/'formal_v2'
 group('selection_rules',rfe,'MANUSCRIPT_HANDOFF_ZH.md')
 scripts('selection_rules/code',rf/'work','engine.py run_development.py finalize_models.py evaluate_models.py locked_current_runtime.py')
 group('selection_rules/evaluation',rf/'outputs/evaluation_augmented_v2','POINT_ESTIMATES.csv INTERVALS.csv PAIRED_DIFFERENCES.csv')
 for prefix,d in [('frozen_models',O/'model_lock_20261022_v1/locked_routes'),('common6',O/'common6_model_lock_20261024_v1/locked_routes'),('selection_rules',rf/'outputs/post_development/locked_models')]:
  for f in sorted(d.rglob('MODEL_LOCK.json')):
   j=js(f);keep={k:j[k] for k in ('family','members','input_columns','actual_input_count','training_n','training_events','calibration_intercept','calibration_slope','training_thresholds') if k in j}
   put(prefix+'/locks',f,json.dumps(keep,indent=2).encode(),str(f.relative_to(d)))
 group('frozen_models/development',O/'ensemble_calibration_20261020_v1/calibrated_internal','CALIBRATED_ELEVEN_FAMILY_FOLD_METRICS.csv CALIBRATED_ELEVEN_FAMILY_SUMMARY.csv INNER_SELECTED_CALIBRATED_PROCEDURE_FOLD_METRICS.csv')
 group('frozen_models/development',O/'formal_development_20261018_v1','RAW_BASE_INTERNAL_COMPARISON.csv RAW_BASE_OUTER_FOLD_RESULTS.csv')
 scripts('frozen_models/code',W/'formal_development_20261018_v1','preprocess.py model_engine.py raw_outer.py search_worker.py')
 for d in sorted((O/'formal_evaluation_20261023_v1').glob('*_*')):
  if d.is_dir() and (d/'INTERVALS.csv').is_file():group('frozen_models/evaluation/'+d.name,d,'POINT_ESTIMATES.csv INTERVALS.csv PAIRED_DIFFERENCES.csv LOCKED_THRESHOLD_BURDEN.csv')
 group('common6/development',O/'common6_internal_assembly_20261024_v1/calibrated_internal','CALIBRATED_ELEVEN_FAMILY_FOLD_METRICS.csv CALIBRATED_ELEVEN_FAMILY_SUMMARY.csv')
 group('common6/evaluation',O/'common6_public_evaluation_20261024_v1','POINT_ESTIMATES.csv INTERVALS.csv SEVERE_CAPTURE_DESCRIPTIVE.csv')
 group('common6/evaluation/MIMIC',O/'novelty_strengthening_20261101_v1/mimic_calendar_v2','POINT_ESTIMATES.csv INTERVALS.csv')
 group('common6/evaluation/MIMIC',root/'correction_runs/clinical_supplement_20261108_v1/results','MIMIC_BRIER_REVERIFIED.csv')
 for stage,n in [('common6_development_20261024_v1','select_and_build_search.py'),('common6_model_lock_20261024_v1','lock_models.py'),('common6_public_evaluation_20261024_v1','evaluate_public.py')]:group('common6/code',W/stage,n)
 group('fixed_flow',O/'fixed_flow_sensitivity_20261024_v1','EXECUTION_CONTRACT.json')
 group('fixed_flow/code',W/'fixed_flow_sensitivity_20261024_v1','fit.py')
 group('fixed_flow/code',W/'fixed_flow_sensitivity_evaluation_current_20261030_r1','evaluate.py build_current_tables.py')
 group('fixed_flow/evaluation',O/'fixed_flow_sensitivity_evaluation_current_20261030_r1/derived_tables_v1','ALL_RAW_POINT_ESTIMATES.csv ALL_SCENARIO_POINT_ESTIMATES.csv ALL_SCENARIO_INTERVALS.csv ALL_PAIRED_COMPARISONS.csv')
 llm=O/'llm_supplement_20261028_v1'
 group('adapted_backbones',llm,'EXPERIMENT_MATRIX.json')
 group('adapted_backbones/evaluation',llm/'delivery_v1','ALL_LLM_PLOT_DATA.csv SOURCE_CALIBRATION_INDEPENDENT.csv LLM_ANALYSIS_REPORT_ZH.md')
 group('adapted_backbones/code',W/llm.name,'formal_benchmark_v1.py prepare_clinical_text_and_folds.py')
 readme='''自建模型构建与评价资料 / Author model development and evaluation

阅读顺序
1. 本文主要名单来自建模与验证附录.xlsx 的按医院留出模型；国内开发与 INSPIRE 9/17/23 项当地模型的字段、建模代码及数据规则在同目录方法_复现附件.zip。600 条资料使用锁定模型，名单比较见 T01–T17；既往临床评分的公式比较另见 T18。
2. frozen_models 给出冻结的地理、时间模型身份、输入、基础算法与集成候选的逐折训练表现及留出评价。以训练人群、系列、时点及字段标识每一个模型。不同队列拟合的模型即使同名也需分别核对。
3. POD1 为后续采样肌酐预测。design 包含五条字段路线与纳入规则，development 列出训练划分固定参数，evaluation 为各留出系列的指标及差值。T19 同时列出 110 个开发折的校准后指标、22 个最终模型评估。训练及模型选择的不确定性未包含在固定评分的配对区间内。
4. input_scale 为术前 1–27 项、两个系列各 27 个固定规模；selection_rules 为按最大平均精确率或一个标准误规则等得到的候选。包括 RF-RFE 与稀疏模型；地理/时间的 RF-RFE 一个标准误规则选 7/2 项。探索性九项与临床指定九项均有独立身份。训练选择、每折字段及留出比较分别查 training、selection/locks 与 evaluation。
5. common6 为跨数据源适配的六项术前模型，保留各自训练结果、模型字段、留出评价与公开资料评价；fixed_flow 为改变分析条件的固定流程敏感性模型。adapted_backbones 登记项目对既有语言模型开展的适配和校准及其评价。上述资料用于追溯开发过程，分别遵循各自的人群与结局定义。
6. CSV 表为冻结汇总，含正负结果。模型锁仅导出整体字段、模型身份和汇总参数。索引 SOURCE_MANIFEST.csv 给出服务器源文件相对项目根的路径及两个 SHA-256。重算依赖原项目的控权数据、固定划分、训练环境与代码依赖。从原项目根执行相应程序时应使用归档环境；独立随附代码用于核查实现。'''
 z.writestr('README_请先读.txt',readme);z.writestr('SOURCE_MANIFEST.csv',as_csv(inventory))
with ZipFile(archive) as z:
 assert z.testzip() is None
 for r in inventory:assert digest(z.read(r['file']))==r['delivered_sha256']
print('T19 sheets:',len(guide),'guide entries;',len(config),'fits;',len(check),'final estimates recomputed;',len(inventory),'indexed source extracts')


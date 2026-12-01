"""Locked heldout evaluation, paired uncertainty, leakage/reproduction audit, and delivery."""
from pathlib import Path
import sys,json,time,hashlib,warnings,tarfile,platform
import numpy as np,pandas as pd,joblib
from scipy.optimize import brentq
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).resolve().parent;OUT=ROOT/"outputs/pod1_update_20261017"
sys.path.insert(0,str(ROOT/"work/python_six_outcomes_20261017"))
from mixed_imputer import MixedImputer
sys.path.insert(0,str(ROOT/"work/interpretation_20261017"))
from synthesis import bootstrap_pair,bootstrap_single,base_metrics,clean_json
from report_helper import markdown_table
sys.path.insert(0,str(CODE))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def writej(p,d):p.write_text(json.dumps(clean_json(d),ensure_ascii=False,indent=2,allow_nan=False)+chr(10))
def metrics(frame):
 m=base_metrics(frame)
 y=frame.y.to_numpy();p=frame.prob_calibrated.to_numpy();z=logit(np.clip(p,1e-8,1-1e-8))
 m["calibration_intercept_offset"]=float(brentq(lambda intercept:np.mean(expit(z+intercept))-y.mean(),-40,40)) if 0<y.sum()<len(y) else None
 m["calibration_slope"]=None
 if 0<y.sum()<len(y):
  try:
   import statsmodels.api as sm
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fit=sm.GLM(y,sm.add_constant(z),family=sm.families.Binomial()).fit()
   m["calibration_slope"]=float(fit.params[1]) if len(fit.params)>1 else None
   m["calibration_warning"]="; ".join(str(w.message)[:200] for w in caught)
  except Exception as error:m["calibration_warning"]=repr(error)
 return m
def cap(frame,q):
 n=len(frame);k=int(np.ceil(n*q));ix=np.lexsort((frame.excel_row.to_numpy(),-frame.prob_calibrated.to_numpy()))[:k]
 event=int(frame.y.sum());true=int(frame.y.to_numpy()[ix].sum())
 return {"capacity":q,"n":n,"events":event,"alerts_n":k,"true_alerts_n":true,"false_alerts_n":k-true,"missed_n":event-true,"ppv":true/k,"sensitivity":true/event if event else None}
def comparisons(proto):
 x=[("all_pod1","all_preop",f) for f in ["LR","RF","XGB","Stacking"]]
 return x+[("matched_endop","matched_preop","LR"),("matched_pod1","matched_endop","LR"),("matched_pod1","matched_preop","LR")]
def main():
 proto=json.loads((OUT/"protocol.json").read_text())
 frozen=json.loads((OUT/"code_freeze_manifest.json").read_text())
 for rel,digest in frozen["files"].items():assert sha(ROOT/rel)==digest,rel
 source=ROOT/proto["source"];assert sha(source)==proto["source_sha256"]
 allsource=pd.read_csv(source,dtype={"group_hash":str}).set_index("excel_row")
 truth=pd.read_csv(OUT/"eligible_cohort.csv",dtype={"group_hash":str}).set_index("excel_row")
 frames={};rows=[];hosp=[];capacity=[];utility=[];audit=[];manifest={}
 counts=pd.read_csv(OUT/"cohort_split_counts.csv")
 for line in ["geography","temporal"]:
  lockpath=OUT/line/"MODEL_LOCK.json";lock=json.loads(lockpath.read_text());assert lock["protocol_sha256"]==sha(OUT/"protocol.json")
  manifest[str(lockpath.relative_to(ROOT))]=sha(lockpath)
  for branch,families in proto["families"].items():
   cache=OUT/line/"imputed"/branch/line
   assert (cache/"SUCCESS.json").stat().st_mtime>=lock["locked_epoch"]
   data=joblib.load(cache/"data.joblib")
   imp=joblib.load(cache/"state.joblib")
   raw=joblib.load(OUT/line/"pairs"/branch/(line+".joblib"))
   cols=data["spec"]["num"]+data["spec"]["cat"]
   assert list(data["train"])==cols==list(data["valid"])==imp.cols
   assert not set(cols)&{"y","clinical_y","pod23","pod23_relative_AKI","stage","first_detection_category"}
   assert not set(data["train_meta"].group_hash)&set(data["valid_meta"].group_hash)
   repeated=imp.transform(raw["valid"][cols])
   pd.testing.assert_frame_equal(repeated,data["valid"],check_exact=True)
   expected=counts[(counts.line==line)&(counts.branch==branch)].iloc[0]
   assert len(data["valid_meta"])==expected.valid_n and data["valid_meta"].y.sum()==expected.valid_events
   for family in families:
    d=OUT/line/line/branch/line/family;path=d/"predictions.csv";frame=pd.read_csv(path,dtype={"group_hash":str})
    assert frame.excel_row.is_unique and frame.y.sum()==expected.valid_events and len(frame)==expected.valid_n
    np.testing.assert_array_equal(frame.y,truth.loc[frame.excel_row,"y"])
    np.testing.assert_array_equal(truth.loc[frame.excel_row,"clinical_y"],allsource.loc[frame.excel_row,"y"])
    assert frame.group_hash.tolist()==truth.loc[frame.excel_row,"group_hash"].tolist()
    assert np.isfinite(frame[["prob_raw","prob_calibrated"]].to_numpy()).all()
    model=joblib.load(d/"model.joblib")
    if family=="Stacking":
     base=[]
     for f in ["LR","RF","XGB"]:
      z=pd.read_csv(OUT/line/line/branch/line/f/"predictions.csv").set_index("excel_row").loc[frame.excel_row]
      base.append(z.prob_raw.to_numpy())
     xx=pd.DataFrame(np.column_stack(base),columns=["LR","RF","XGB"])
     with threadpool_limits(limits=1):prob=model["meta_model"].predict_proba(xx)[:,1]
    else:
     ix=data["valid_meta"].set_index("excel_row").loc[frame.excel_row].index
     valid=data["valid"].copy();valid.index=data["valid_meta"].excel_row
     with threadpool_limits(limits=1):prob=model["pipeline"].predict_proba(valid.loc[ix])[:,1]
    if family=="XGB":np.testing.assert_array_equal(prob.astype(np.float32),frame.prob_raw.to_numpy().astype(np.float32))
    else:np.testing.assert_allclose(prob,frame.prob_raw,rtol=0,atol=1e-12)
    z=np.log(np.clip(np.asarray(prob),1e-6,1-1e-6)/(1-np.clip(np.asarray(prob),1e-6,1-1e-6))).reshape(-1,1)
    cal=model["calibrator"].predict_proba(z)[:,1]
    np.testing.assert_allclose(cal,frame.prob_calibrated,rtol=0,atol=1e-10)
    alerts=frame.alert80.astype(str).str.lower().eq("true").to_numpy()
    assert np.array_equal(cal>=model["threshold80"],alerts)
    info={"line":line,"branch":branch,"family":family}
    frames[(line,branch,family)]=frame
    rows.append(dict(**info,**metrics(frame)))
    for center,g in frame.groupby("center"):hosp.append(dict(**info,center=int(center),**metrics(g)))
    for q in proto["predefined_alert_capacities"]:capacity.append(dict(**info,**cap(frame,q)))
    for t in proto["probability_thresholds"]:
     y=frame.y.to_numpy();alert=frame.prob_calibrated.to_numpy()>=t
     tp=int((alert&(y==1)).sum());fp=int((alert&(y==0)).sum())
     utility.append(dict(**info,threshold=t,n=len(y),events=int(y.sum()),net_benefit=(tp-fp*t/(1-t))/len(y),treat_all_net_benefit=(y.sum()-(len(y)-y.sum())*t/(1-t))/len(y),treat_none_net_benefit=0))
    audit.append(dict(**info,status="passed",n=len(frame),events=int(frame.y.sum()),heldout_imputer_after_lock=True,predictor_no_future_outcome=True,imputer_transform_reproduced=True,model_predictions_reproduced=True,threshold_alerts_reproduced=True))
    for file in [path,d/"model.joblib",d/"SUCCESS.json",d/"tuning.json",cache/"SUCCESS.json",cache/"state.joblib"]:
     manifest[str(file.relative_to(ROOT))]=sha(file)
 pd.DataFrame(rows).to_csv(OUT/"heldout_metrics.csv",index=False)
 pd.DataFrame(hosp).to_csv(OUT/"hospital_metrics.csv",index=False)
 pd.DataFrame(capacity).to_csv(OUT/"fixed_capacity_metrics.csv",index=False)
 pd.DataFrame(utility).to_csv(OUT/"decision_curve.csv",index=False)
 pd.DataFrame(audit).to_csv(OUT/"model_reproduction_audit.csv",index=False)
 # All comparison definitions were frozen before fitting; conditional paired bootstrap.
 pairrows=[];intervals={}
 for line in ["geography","temporal"]:
  for first,second,family in comparisons(proto):
   label=first+"_minus_"+second
   pairrows.extend(bootstrap_pair(frames[(line,first,family)],frames[(line,second,family)],label,line+"_"+family,rep=proto["uncertainty"]["replicates"]))
  for branch in ["all_preop","all_pod1"]:
   intervals[line+"_"+branch+"_LR"]=bootstrap_single(frames[(line,branch,"LR")],rep=proto["uncertainty"]["replicates"])
 pairtable=pd.DataFrame(pairrows);pairtable.to_csv(OUT/"paired_incremental_value.csv",index=False)
 writej(OUT/"primary_intervals.json",intervals)
 writej(OUT/"locked_prediction_manifest.json",manifest)
 for rel,digest in manifest.items():assert sha(ROOT/rel)==digest
 table=pd.DataFrame(rows);primary=table[(table.family=="LR")&table.branch.isin(["all_preop","all_pod1"])]
 captable=pd.DataFrame(capacity);primarycap=captable[(captable.family=="LR")&captable.branch.isin(["all_preop","all_pod1"])]
 dateaudit=json.loads((OUT/"date_parse_acceptance.json").read_text())
 parts=["# POD1肌酐更新模型：开发、独立评估与复现核查","",
 "本轮分析已完成。研究终点为POD1样本未达到两项肌酐数值界值后，后续POD2–3样本达到术前基线1.5倍。它是采样时段定义的后续肌酐终点，区别于原7日临床AKI；不把它称为精确术后24小时模型，也不声称已经排除了此前尿量型AKI。","",
 "候选人群2947例、38个后续事件。POD1校正肌酐及其与基线的比值作为更新信息；未加入POD2–3资料、原AKI标签/分期、累计术后治疗或检测类别作为特征。无尿量时长和RRT字段可用于此轮重建。诊断所需肌酐均为可用观测值，没有插补诊断测量来创造结局。","",
 "## 数据与开发设计","",
 markdown_table(["开发线","输入","开发例数","事件","验证例数","事件"],counts[["line","branch","train_n","train_events","valid_n","valid_events"]].values.tolist()),"",
 "沿用原冻结医院/时间划分及5外层、3内层记录组折。时间线保留原跨时段组隔离，排除2条不在原分组中的POD1候选记录，未重新随机划分。医院线固定Python mean-mode，时间线固定Python CART，分别在每个新训练折内重新拟合；这些是预先指定的原开发方案，不称为本终点的最优插补。未重复原术前/术毕模型的有效插补或开发。","",
 "主模型在查看验证预测前指定为L2惩罚逻辑回归，主要增益指标为POD1减术前的Brier差。LR/RF/XGB使用既有有限候选网格，Stacking固定三类基学习器；只在训练内部调参、校准及确定80%敏感度目标阈值。三时点完整记录子集仅比较LR，避免以更少事件启动新的大规模模型筛选。","",
 "原术前全模型27个变量，POD1更新增加1项实测信息（POD1肌酐）及1项衍生比值。三时点子集术毕38项，POD1在此基础上增加上述更新信息。未以单因素P值作入模门槛，未针对验证集表现选特征或更换主模型。","",
 "## 预先指定LR的验证结果","",
 markdown_table(["开发线","输入","n","事件","AUROC","AP","Brier","O/E","检出","预警","漏诊"],[[r.line,r.branch,r.n,r.events,r.auroc,r.ap,r.brier,r.observed_expected,r.true_alerts_n,r.alerts_n,r.missed_n] for r in primary.itertuples()]),"",
 "O/E为实际事件数除以预测事件数；AUROC/AP越高越好，Brier越低越好。AP须结合约1%的验证发生率理解。阈值由训练确定，表中实际敏感度可以低于80%。",
 "",markdown_table(["比较","指标","差值","95%配对区间","有效重采样"],[[r.analysis,r.metric,r.difference,f"{r.lower95:.5f} 至 {r.upper95:.5f}",r.replicates] for r in pairtable[(pairtable.analysis.isin(["geography_LR","temporal_LR"]))&pairtable.comparison.eq("all_pod1_minus_all_preop")].itertuples()]),"",
 "2000次医院分层记录组重采样，条件于固定验证预测；不能代表重新开发模型的全部不确定性。三时点时间验证仅6个事件，所有算法及子集比较均保留区间，不能凭单个最高点估计断言稳定优势。","",
 "## 固定预警容量","",
 markdown_table(["开发线","输入","容量","预警","检出","漏诊","PPV"],[[r.line,r.branch,r.capacity,r.alerts_n,r.true_alerts_n,r.missed_n,r.ppv] for r in primarycap.itertuples()]),"",
 "10%/20%容量在拟合前预定；验证中按预测概率排序，概率并列按原始行号确定顺序，不使用真实结局选预警。它是给定资源容量的排序表现，不等于已锁定的可部署概率阈值。","",
 "## 如何解释三时点比较","",
 "三时点使用完全相同的POD1候选患者和后续结局，因此可比较条件于这个候选人群的信息增益。但人群资格依赖POD1及后续检测可用性，不能把这里的术前/术毕结果当作从手术前对全部患者应用时的效能，也不能直接与原157例临床AKI模型的AUC作高低比较。原术前、术毕研究仍保留各自真实预测场景。","",
 "原临床标签与本轮派生终点并列保留。33条标签/化验核查候选仍需进一步来源核对，未为提高结果自动改标签。","",
 f'混合格式手术日期解析核查：候选人群默认解析可用{dateaudit["default_parser_usable"]}例，显式混合格式解析可用{dateaudit["mixed_format_usable"]}例。本轮采样日期显示已修正；医院/时间成员沿用原冻结清单，不以新解析结果重分组。日期仅是按POD推定的日历范围，未补造小时或精确发病时刻。',"",
 "全4013条记录的采样日期显示另存于all_record_inferred_sample_dates_corrected.csv；它取代旧版默认解析遗漏日期的显示文件，不改动AKI数值规则、临床标签或原时间分组。"+chr(10)+chr(10)+"缺失后续肌酐的病例未被假定为无AKI；本轮结果适用于具备这三次可用肌酐的患者。sampling_eligibility_by_hospital.csv给出各院保留与未保留人数及原临床AKI数，供识别检测选择的影响。","",
 "所有22套最终预测已从保存的模型和插补状态复现，原标签逐条对齐；逐院校准、预警负担、决策曲线及其他算法结果见CSV。正式临床使用仍需要与实际采样时序和可用人群一致的验证。","",
 "依据：[KDIGO2012，2.1.1–2.1.2](https://kdigo.org/wp-content/uploads/2016/10/KDIGO-2012-AKI-Guideline-English.pdf)。",""]
 (OUT/"POD1_REPORT_ZH.md").write_text(chr(10).join(parts))
 # Supply exact paths and versions without modifying the shared environment.
 import sklearn,xgboost,scipy,openpyxl
 writej(OUT/"runtime_versions.json",{"python":platform.python_version(),"executable":sys.executable,"pandas":pd.__version__,"numpy":np.__version__,"scikit_learn":sklearn.__version__,"xgboost":xgboost.__version__,"scipy":scipy.__version__,"joblib":joblib.__version__,"openpyxl":openpyxl.__version__,"shared_environment_mutated":False})
 writej(OUT/"final_acceptance.json",{"status":"passed","heldout_pipelines":len(audit),"development_pipelines":110,"paired_comparisons":14,"bootstrap_replicates":2000,"diagnostic_values_observed_only":True,"original_labels_preserved":True,"validation_not_used_for_selection":True,"source_sha256":sha(source),"original_code_sha_verified":True,"completed_epoch":time.time()})
 print("POD1_REPORT_COMPLETE",json.dumps(clean_json(primary.to_dict("records")),ensure_ascii=False),flush=True)
if __name__=="__main__":main()

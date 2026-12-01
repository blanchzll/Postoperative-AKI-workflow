"""Interpret frozen results and quantify prespecified LR alert-capacity differences."""
from pathlib import Path
import sys,json,time
import numpy as np,pandas as pd,joblib
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"outputs/pod1_update_20261017"
sys.path.insert(0,str(ROOT/"work/interpretation_20261017"))
from synthesis import groups,sample_index,clean_json
from report_helper import markdown_table
def writej(p,d):p.write_text(json.dumps(clean_json(d),ensure_ascii=False,indent=2,allow_nan=False)+chr(10))
def main():
 assert json.loads((OUT/"final_acceptance.json").read_text())["status"]=="passed"
 metrics=pd.read_csv(OUT/"heldout_metrics.csv");paired=pd.read_csv(OUT/"paired_incremental_value.csv")
 diagnostics=[];capacityrows=[]
 for row in metrics.itertuples():
  d=OUT/row.line/row.line/row.branch/row.line/row.family
  frame=pd.read_csv(d/"predictions.csv");model=joblib.load(d/"model.joblib")
  coef=float(model["calibrator"].coef_[0,0]);pred=frame.prob_calibrated.to_numpy()
  diagnostics.append({"line":row.line,"branch":row.branch,"family":row.family,"training_fitted_calibration_slope":coef,"prediction_min":float(pred.min()),"prediction_max":float(pred.max()),"prediction_quantiles":np.quantile(pred,[.05,.5,.95]).tolist(),"assessment_calibration_slope":row.calibration_slope,"ranking_reversed_by_training_calibration":coef<0})
 for line in ["geography","temporal"]:
  frames=[]
  for branch in ["all_preop","all_pod1"]:
   frames.append(pd.read_csv(OUT/line/line/branch/line/"LR/predictions.csv").sort_values("excel_row").reset_index(drop=True))
  first,second=frames
  assert first[["excel_row","group_hash","center","y"]].equals(second[["excel_row","group_hash","center","y"]])
  y=first.y.to_numpy();r=first.excel_row.to_numpy();p0=first.prob_calibrated.to_numpy();p1=second.prob_calibrated.to_numpy()
  blocks=groups(first);rng=np.random.default_rng(20261017)
  def score(ix,q):
   k=int(np.ceil(len(ix)*q));a=np.lexsort((r[ix],-p0[ix]))[:k];b=np.lexsort((r[ix],-p1[ix]))[:k]
   tp0=y[ix][a].sum();tp1=y[ix][b].sum();ev=y[ix].sum()
   return np.array([tp1-tp0,(tp1-tp0)/ev if ev else np.nan,(tp1-tp0)/k])
  values={q:[] for q in [.1,.2]}
  for _ in range(2000):
   ix=sample_index(blocks,rng)
   for q in values:values[q].append(score(ix,q))
  for q,v in values.items():
   vv=np.asarray(v);point=score(np.arange(len(first)),q)
   for j,metric in enumerate(["true_alerts_n","sensitivity","ppv"]):
    good=vv[:,j][np.isfinite(vv[:,j])]
    capacityrows.append({"line":line,"family":"LR","capacity":q,"metric":metric,"difference":point[j],"lower95":float(np.quantile(good,.025)),"upper95":float(np.quantile(good,.975)),"replicates":len(good),"comparison":"all_pod1_minus_all_preop"})
 pd.DataFrame(capacityrows).to_csv(OUT/"fixed_capacity_paired_differences.csv",index=False)
 writej(OUT/"calibration_diagnostics.json",diagnostics)
 rows=[]
 for line in ["geography","temporal"]:
  for metric in ["auroc","ap","brier"]:
   q=paired[(paired.analysis==line+"_LR")&paired.comparison.eq("all_pod1_minus_all_preop")&paired.metric.eq(metric)].iloc[0]
   rows.append([line,metric,q.difference,f"{q.lower95:.6f} 至 {q.upper95:.6f}"])
 lines=["# POD1分析的结果判断","",
 "本轮模型、原分组、原方法和阈值均保持锁定。以下解释使用实际留出结果，不改变模型或再选择插补方法。","",
 markdown_table(["开发线","指标","POD1−术前","95%配对区间"],rows),"","预先指定的主要指标是LR Brier差："]
 for line in ["geography","temporal"]:
  r=paired[(paired.analysis==line+"_LR")&paired.comparison.eq("all_pod1_minus_all_preop")&paired.metric.eq("brier")].iloc[0]
  judgment="区间完全低于0，支持本留出集概率误差降低" if r.upper95<0 else "区间包含0，尚不能确认本留出集概率误差降低" if r.lower95<=0<=r.upper95 else "区间高于0，提示本留出集概率误差增加"
  lines.append(f"- {line}：差值{r.difference:.7f}；{judgment}。")
 lines+=["","我的判断：POD1肌酐提供了后续风险排序信息，但更新收益应同时看概率误差、AP和预警负担。不能仅凭两条线的AUROC点估计上升，就写成已经证实稳定临床获益。",""]
 for line in ["geography","temporal"]:
  rr=metrics[(metrics.line==line)&metrics.family.eq("LR")&metrics.branch.eq("all_pod1")].iloc[0]
  lines.append(f'{line}的POD1-LR：O/E={rr.observed_expected:.3f}，校准斜率={rr.calibration_slope:.3f}。O/E低于1代表总体预测事件数偏多；斜率明显偏离1，说明概率范围仍需在进一步研究中检验，不能称为校准已充分稳定。')
 lines+=["","在预先指定的10%和20%预警容量下，分别比较检出数；区间来自2000次医院分层记录组重采样，概率并列按行号排序，未用真实标签确定预警名单。","",
 markdown_table(["开发线","容量","额外检出数","95%配对区间"],[[r["line"],r["capacity"],r["difference"],f'{r["lower95"]:.1f} 至 {r["upper95"]:.1f}'] for r in capacityrows if r["metric"]=="true_alerts_n"]),"",
 "次要比较中，RF、XGB及Stacking加入POD1信息后的Brier差区间在两条开发线均低于0，提示概率误差有一致改善。该发现保留为预先指定的次要结果，未据此事后改选主模型；其他指标和校准表现仍需共同解释。","","全术前输入的Stacking在医院/时间留出中的AUROC分别约0.310/0.413，低于0.5。保存模型复现与组隔离核查均通过；模型概率范围、训练校准方向和留出校准斜率已列在calibration_diagnostics.json。这是该小事件终点下的真实不稳定结果，不能从汇总图表中删除，也不据此用验证结局翻转概率或重调模型。POD1-Stacking表现改善并不等于Stacking已优于预先指定LR或原7日AKI模型。","",
 "三时点LR比较在同一候选子集内完成：医院留出1065例/12事件，时间留出753例/6事件。完整三时点结果及配对区间保留在主表和paired_incremental_value.csv。样本检测可用性决定入选，因此这里的术前/术毕模型是条件于POD1候选资格的比较，不用于替换原手术前真实预测场景。","",
 "稿件处理建议：正文继续围绕原7日临床AKI的术前模型及医院、时间评估；术毕扩展报告医院与时间验证结果的差异；POD1肌酐更新单列为定义明确的次要分析。它带来了可以报告的更新信号，同时暴露了低事件数下的校准与Stacking稳定性问题。",""]
 (OUT/"POD1_INTERPRETATION_ZH.md").write_text(chr(10).join(lines))
 primary=metrics[(metrics.family=="LR")&metrics.branch.isin(["all_preop","all_pod1"])]
 eng=["# Results: secondary POD1 update analysis",""]
 for line in ["geography","temporal"]:
  pre=primary[(primary.line==line)&primary.branch.eq("all_preop")].iloc[0];post=primary[(primary.line==line)&primary.branch.eq("all_pod1")].iloc[0]
  b=paired[(paired.analysis==line+"_LR")&paired.comparison.eq("all_pod1_minus_all_preop")&paired.metric.eq("brier")].iloc[0]
  eng.append(f'In the {line} holdout ({int(post.n):,} records; {int(post.events)} events), the prespecified logistic regression update changed AUROC from {pre.auroc:.3f} to {post.auroc:.3f}, average precision from {pre.ap:.3f} to {post.ap:.3f}, and Brier score from {pre.brier:.6f} to {post.brier:.6f}. The paired Brier difference was {b.difference:.7f} (95% interval {b.lower95:.7f} to {b.upper95:.7f}). The updated model had an observed-to-expected event ratio of {post.observed_expected:.3f}.')
 eng+=["","These findings indicate additional ranking information from POD1 creatinine, while calibration, precision-recall performance, and alert burden require separate consideration. This secondary sampled-creatinine endpoint should not be conflated with the original seven-day clinical AKI outcome or interpreted as strict 24-hour prediction.",""]
 (OUT/"POD1_RESULTS_EN.md").write_text(chr(10).join(eng))
 writej(OUT/"interpretation_acceptance.json",{"status":"passed","prespecified_primary_retained":"LR","capacity_bootstrap_attempts":2000,"test_predictions_modified":False,"calibration_diagnostics_records":len(diagnostics),"completed_epoch":time.time()})
 print("POD1_INTERPRETATION_COMPLETE")
if __name__=="__main__":main()

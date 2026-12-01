from pathlib import Path
import hashlib,json,datetime
import pandas as pd
R=Path("/workspace/aki-prediction-manuscript/correction_runs/full_data_20261025_postslot")
O=R/"outputs/published_benchmark_comparison_20261024_v1"
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
review=json.loads((O/"REVIEW_ACCEPTANCE.json").read_text())
assert review["status"].startswith("PASS")
p=pd.read_csv(O/"POINT_ESTIMATES.csv");ci=pd.read_csv(O/"INTERVALS.csv");dif=pd.read_csv(O/"PAIRED_DIFFERENCES.csv")
def row(context,model):return p.loc[(p.context==context)&(p.model==model)].iloc[0]
def delta(context,comparison,metric,digits=2):
 z=dif.loc[(dif.context==context)&(dif.comparison==comparison)&(dif.metric==metric)].iloc[0]
 return f"{z.estimate:.{digits}f} [{z.lower95:.{digits}f}, {z.upper95:.{digits}f}]"
def md(headers,rows):
 return "| "+" | ".join(headers)+" |\n| "+" | ".join(["---"]*len(headers))+" |\n"+"\n".join("| "+" | ".join(map(str,r))+" |" for r in rows)+"\n"
text="""# 已发表AKI模型同患者支持比较与全文核查报告

本批已完成4个原分区比较、每分区2000次医院内患者组重采样，共8000次；另以独立标量公式复算2274条评价记录，并重新汇总所有区间。原始主队列3710/171、配对2428/122和所有冻结模型保持不变。

结论是：SIM-AKI是可落实的术毕主要文献参照；本次上传的Chen等老年腹部手术文章可作为限定人群、基于表4系数的排序补充。现有结果不支持我们的模型在所有指标、所有分区中全面优于既有工具。不要为了凑齐第三个模型，把缺少变量的评分、文献变量重训或同一模型的校准版算作另一个已发表工具。

## 1. 文献和比较资格

|参照|本次实施|关键限定|
|---|---|---|
|SIM-AKI，Sim等，Journal of Internal Medicine 2026，DOI 10.1111/joim.70130|发表的两条多项logit与三分类softmax；AKI风险为1期与2/3期概率之和|实际术中红细胞输注、实际手术时长，属术毕参照；原文未明确CKD-EPI年份及贫血Hb界值，采用预先声明映射并报告敏感性|
|Chen等，Analysis of risk factors and development of a prediction model for acute kidney injury in elderly patients after abdominal surgery，JFMA 2026，DOI 10.1016/j.jfma.2026.05.063|表4的9个已发表系数计算线性排序分数|没有发表截距，不产生原模型概率；只在≥60岁、明确开腹、可观测输入完整的病例应用|
|Zorrilla-Vaca等，Risk factors for acute kidney injury in an enhanced recovery pathway for colorectal surgery，Surgery Today 2021/online2020，DOI 10.1007/s00595-020-02107-2|全文核查，未评分|三变量模型缺少唯一系数/截距/组合规则；正文AUC0.756与实际ROC图0.668不一致，不能拼接多因素风险表冒充该模型|
|OAKS、SPARK|保留资格结论，未强行评分|未采集RAAS用药等必需输入，不能记为无用药；SPARK还缺尿蛋白、血钠及预计手术时长等|

SIM-AKI与Chen原研究均主要采用肌酐诊断。中国本次统一采用已核查的临床7日AKI（包含确认的急性RRT），术前基线窗口为30天；Chen原文为术前7天。这里比较的是同一中国临床终点下的表现，没有反向修改中国结局，也不把不同研究论文的AUC直接排队。

新增参照的资格、映射、比较与种子在本次参照评分前已写入ANALYSIS_CONTRACT.json。它属于研究开展中新增的支持比较，不冒称预注册主分析；原最终评价数据此前已查看，不更改原V1或按本次成绩换主模型。

## 2. SIM-AKI同患者术毕比较

纳入配对子队列中原公式必需输入均有观测值、年龄≥18、术前SCr<176.8 μmol/L且2009/2021 CKD-EPI均≥30的2389条。39条不符合完整输入/源肾功能限制，仅从本支持比较排除，不从主队列排除。两套eGFR定义在完全相同的评价患者中比较。

已直接由用户确认：全部择期，急诊=0；AX是红细胞输注量，不包含BD血浆。其余固定映射为：胃肠恶性肿瘤/主要腹部手术=1，白蛋白<35 g/L，贫血男性Hb<130/女性<120 g/L，实际分钟/60。采用2009无Black乘数为主要操作定义，2021为固定敏感性；不声称与未获取的原Shiny软件逐字节一致。

下表是主要操作定义2009。原公式结果与仅用对应中国开发集估计logit截距/斜率的适配版分开；适配版不算第二个独立工具。
"""
labels={"our_endop_cal":"本研究术毕，冻结校准","SIM_original_2009":"SIM-AKI原公式，声明映射","SIM_development_recalibrated_2009":"SIM-AKI，中国开发集适配"}
rows=[]
for context,label in [("SIM_geography","地理"),("SIM_temporal","时间")]:
 for model in labels:
  a=row(context,model)
  rows.append([label,labels[model],f"{int(a['n'])}/{int(a.events)}",f"{a.AUROC:.4f}",f"{a.AP:.4f}",f"{a.Brier:.5f}",
    f"{a.observed_expected:.2f}",int(a.capacity10_captured_n),f"{int(a.capacity20_captured_n)}/{int(a.capacity20_reviewed_n)}",f"{100*a.capacity20_PPV:.2f}%"])
text+=md(["分区","模型","例数/AKI","AUROC","AP","Brier","O:E","10%容量检出","20%检出/复核","20% PPV"],rows)
text+="\n主要配对差（本研究术毕校准减SIM-AKI原公式）：\n\n"
rows=[]
for context,label in [("SIM_geography","地理"),("SIM_temporal","时间")]:
 comp="our_endop_cal MINUS SIM_original_2009"
 rows.append([label,delta(context,comp,"AUROC",4),delta(context,comp,"AP",4),delta(context,comp,"capacity20_captured_per1000",2)])
text+=md(["分区","AUROC差[95%区间]","AP差[95%区间]","20%容量每千例额外检出[95%区间]"],rows)
text+="""
地理分区在20%容量下多检出3例，时间分区多检出1例；两者每千例增量区间均包含0。地理AUROC点值较高、时间较低；AP两分区均为SIM-AKI较高。10%容量地理检出相同，时间SIM-AKI多检出2例。不能选择只讲有利的20%容量或仅AUROC，也不能据区间跨0宣称等效/非劣效。

SIM-AKI原公式O:E低于1，表示总体预测事件数偏多；中国开发集适配改善了其Brier点估计，但时间评价仍存在总体过预测。本研究术毕模型在时间分区同样有过预测。开发与评价发生率及病例构成不同是需要报告的背景，不能仅凭此确定偏移机制，更不能在最终评价标签上再次校准后当作独立验证。

2021 eGFR敏感性全部保留：地理SIM-AKI AUROC0.6972、AP0.1793，20%捕获27例；时间AUROC0.6847、AP0.1783，20%捕获14例。它不改变本次“没有全面胜出”的解读。完整原始/校准风险、两种eGFR、术前风险延用参照及所有区间见CSV。

## 3. Chen老年腹部手术模型：限定排序补充

实际正文Table4提供9个系数：年龄、白蛋白、血红蛋白、气腹时长、aCCI≥4、糖尿病、高血压、低蛋白血症和贫血。系数按原表使用，未凭列线图猜截距。原文明确开腹患者气腹时长为0，因此不拿手术时长代替气腹时长，也不把腹腔镜中转开腹病例记为0。

标准年龄调整Charlson包含活动性实体瘤时，60岁以上加年龄至少2分、肿瘤至少2分，aCCI≥4记1；没有宣称重建全部Charlson。该项在本子人群为常数，不改变子人群内部排序。低蛋白按文中<35 g/L及本队列术前白蛋白操作化；原文未提供可核对的完整计算软件，表4系数与列线图细节不能保证完全一致，故命名为“已发表系数排序参照”。

全源3710条中276条、30例AKI符合此限定。保留原地理/时间分区，比较的是同一已知开腹术毕评估时点的源系数排序与本研究术前风险延用；并非完整38输入术毕模型在全人群的检验。
"""
rows=[]
for context,label in [("Chen_geography","地理"),("Chen_temporal","时间")]:
 for model,name in [("Chen_Table4_ordinal_score","Chen表4排序"),("our_full_preop_carryforward_cal","本研究27项术前延用"),("our_compact_preop_carryforward_cal","本研究9项术前延用")]:
  a=row(context,model);rows.append([label,name,f"{int(a['n'])}/{int(a.events)}",f"{a.AUROC:.4f}",f"{a.AP:.4f}",int(a.capacity10_captured_n),f"{int(a.capacity20_captured_n)}/{int(a.capacity20_reviewed_n)}"])
text+=md(["分区","参照","例数/AKI","AUROC","AP","10%容量检出","20%检出/复核"],rows)
text+="""
地理评价仅41例、11事件；时间90例、6事件，区间较宽，方向也不同。不能据此证明某一模型在老年开腹人群中稳定最佳，也不能将其AP与发生率不同的SIM-AKI人群直接比较。时间2000次重采样中2次无事件，AUC/AP差的有效重复为1998；未删除后补足有利重复。

Chen缺截距不妨碍风险排序，却使原生Brier、概率校准与DCA不可识别；本批未制造这些数值。也未将其原文报道AUC与本队列AUC直接比较。本比较属于补充参照，不能称两个完整原模型计算器都已精确复现。

## 4. 对正文主线的作用

本研究的可检验价值仍是信息需求、同患者术毕增量、选择性整合及跨医院/时间的实际收益。发表模型基准让这个问题更具体：已有工具能达到怎样的排序、检出和概率质量，增加本地输入/模型复杂度带来了多少额外价值。本次不支持将“复杂模型全面超越已有工具”作为卖点；也不取消已完成的术前—术毕比较。增加信息与更换算法的效应继续由原同算法对照区分。

建议正文至少呈现SIM-AKI主比较及不利的AP结果，Chen限定排序放补充。完整方法范围、eGFR/贫血操作定义、源结局差异和小样本不确定性在对应结果处说明。若要第三个可忠实应用的已发表工具，需取得其实际缺失输入或唯一参数，不能凭模型数量要求填0或拼公式。

## 5. 复核、来源和文件

- 资格/锁定：ANALYSIS_CONTRACT.json、QUALIFICATION.json、MODEL_MAPPING_LOCK.json。
- 结果：COHORT_FLOW.csv、POINT_ESTIMATES.csv、INTERVALS.csv、PAIRED_DIFFERENCES.csv、BOOTSTRAP_RECEIPTS.json。
- 分开保存：DEVELOPMENT_RECALIBRATORS.json；原公式/适配版均未用评价标签拟合。
- 验收：FIT_AND_EVALUATION_ACCEPTANCE.json与REVIEW_ACCEPTANCE.json。48 CPU并行完成8000次有限任务，原PID已退出、锁释放；没有为利用率强行改GPU方法。
- 私有文件：患者/手术标识、资格记录和个体预测保持项目私有；用户PDF不放入自动公开材料。
- 源主文：https://pmc.ncbi.nlm.nih.gov/articles/PMC13429003/ ；Chen DOI：https://doi.org/10.1016/j.jfma.2026.05.063 ；Zorrilla DOI：https://doi.org/10.1007/s00595-020-02107-2 。
- eGFR声明映射核对：NIDDK成人公式与原CKD-EPI研究；不是反推SIM作者未说明的版本：https://www.niddk.nih.gov/research-funding/research-programs/kidney-clinical-research-epidemiology/laboratory/glomerular-filtration-rate-equations/adults 、https://pmc.ncbi.nlm.nih.gov/articles/PMC4398023/ 。

本批比较完成，不代表研究计算器、全部图稿视觉审阅、复现包和完整稿件已经完成。
"""
(O/"RESULTS_INTERPRETATION_ZH.md").write_text(text)
j={"status":"PASS_reviewed_results_report_generated","report_sha256":sha(O/"RESULTS_INTERPRETATION_ZH.md"),
   "review_acceptance_sha256":sha(O/"REVIEW_ACCEPTANCE.json"),"analysis_contract_sha256":sha(O/"ANALYSIS_CONTRACT.json"),
   "SIM_AKI_formal_mapping_reference_complete":True,"Chen_Table4_qualified_ordinal_support_complete":True,
   "two_full_exact_published_calculators_claimed":False,"universal_superiority_claimed":False,
   "whole_project_complete":False,"time_beijing":datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()}
(O/"REPORT_ACCEPTANCE.json").write_text(json.dumps(j,ensure_ascii=False,indent=2)+"\n")
print(json.dumps(j))

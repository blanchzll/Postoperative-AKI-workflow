"""Record the source/code/result/pixel review performed by the analysis owner."""
from pathlib import Path
import json
import datetime
import pandas as pd
from fit_scale import ROOT, PROJECT, e, read, write, PROTOCOL_SHA

OUT = ROOT / "outputs/scientific_review"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    issues = [
        ("S01", "confirmed_error", "P1", "三个KNN查询的批量一致性", "outputs/knn_query_repair_v2/before/FIT_FAILURE.json", "平方范数欧氏距离在训练自距离附近产生消减误差，影响逆距离权重，一致性差达到1e-7量级。", "保留321合格节点与3个原拟合对象，版本化确定性查询适配器。直接相减求欧氏距离，零距按原权重规则处理。9个源内层算子概率差最大1.11e-16，AP均相同。", "保留原失败和部分对象；固定sklearn1.5.2，适配器依赖该已核API。", "resolved", "保留修复后K20/21/23的固定K源OOF，保留原候选选择。"),
        ("S02", "confirmed_error", "P2", "异常退出前进度滞后", "outputs/knn_query_repair_v2/before/STATUS.json|outputs/knn_query_repair_v2/RECOVERY_ACCEPTANCE.json", "future异常先进入进程池退出等待，使240/324摘要滞后于实际321个保存节点。", "以节点、真实unit及最终回执续接，独立v2恢复三个查询资格后组装全部54锁。原日志作为历史保存。", "历史摘要仅对应当时控制流。当前使用最终验收索引。", "resolved", "只引用最终实际节点数和已退出unit。"),
        ("S03", "risk", "P1", "固定规模校准与自适应规模校准的身份", "outputs/post_development/MODEL_MANIFEST.json|outputs/selection_and_burden/ORIGINAL_SIZE_RULES.csv", "oneSE在各外层训练折会改变K，固定K则每折保持同一规模，两者原始OOF与校准映射不同。", "54个固定K系统逐一生成各自五折外层原始OOF并拟合源校准；原oneSE/maxAP系统单独保留作比较。", "原始最终模型相同也可能有不同概率映射。", "controlled", "按明确系统身份报告捕获、概率和阈值。"),
        ("S04", "risk", "P1", "九项的来源与最优性", "outputs/summary/SOURCE_SELECTED_SIZE_RECOMMENDATIONS.csv|outputs/summary/NEW_NINE_DIRECT_PAIRED_COMPARISONS.csv", "原临床九项与新RF-RFE九项的字段和开发来源不同，原数据未给出临床九项上限。", "将K9登记为评价暴露后追加探索节点。统一保留全部1至27路径及maxAP/oneSE规则。", "临床偏好、实际成本和可接受损失尚未量化。", "claim_disposition", "撤回九项唯一最优以及新RFE追溯解释原临床九项来源的表述。"),
        ("S05", "risk", "P1", "新九项捕获差与优效/等效推断", "outputs/summary/NEW_NINE_DIRECT_PAIRED_COMPARISONS.csv", "主要20%配对区间包含零并覆盖一定获益和损失；区间跨零不能推出等效。", "逐人群报告点差、95%区间和实际捕获例数，完整保留不利比较。", "可接受损失需要临床判断。", "claim_disposition", "保留比较证据，收窄普遍优效与临床等效主张。"),
        ("S06", "risk", "P1", "开发AP选择与留出表现", "outputs/summary/SOURCE_SELECTED_SIZE_RECOMMENDATIONS.csv|outputs/evaluation/PAIRED_DIFFERENCES.csv", "时间maxAP选择12项；其20%捕获低于原全27，完整术前差为-8.318/1000，区间[-13.072,-3.565]。", "保留原源侧选择及该不利留出结果。按规则分别解释AP最大化和oneSE压缩结果。", "规模、字段、模型家族及超参数同时变化，替代解释包括模型复杂度、开发选择变动和人群迁移。", "claim_disposition", "保留开发-目标不一致，撤回增加字段或开发AP最优就保证临床捕获更好的归因。"),
        ("S07", "risk", "P1", "训练侧选择变动与概率含义", "outputs/selection_and_burden/FEATURE_STABILITY_BY_K.csv|outputs/selection_and_burden/FAMILY_PARAMETER_SELECTION_FREQUENCY.csv", "五个外层训练集相互重叠；K增大也会机械性提高集合重叠。", "报告每K的五折特征频率、10对Jaccard、家族/参数变动和完整内层字段路径。", "这些是既有训练重划分的描述。固定预测患者bootstrap区间另有条件范围。", "claim_disposition", "将K9的0.804/0.920平均Jaccard限定为折间集合相似度。"),
        ("S08", "unknown", "P1", "字段数、原始依赖与真实采集成本", "outputs/selection_and_burden/FIELD_SOURCE_ENCODING_AVAILABILITY.csv|outputs/selection_and_burden/INPUT_DEPENDENCY_INTERPRETATION.csv", "重新计算BMI依赖身高和体重；从日期重建术前住院天数依赖两日期。当前源同时保留已记录字段和授权纠正字段。血常规和生化可能共享工作流，实际工时、费用、结果回报时点未知。", "拆出依赖并集、工作流类别及27字段来源、编码、单位、时点证据表。K9两线在BMI/住院天数重新派生场景下依赖计数均11，已记录字段可直接复用。", "依赖数是计算/记录代理，实际边际成本取决于当地既有资料与采集过程。", "scope_limited", "保留负担代理，临床推荐规模按实际成本与损失偏好另作判断。"),
        ("S09", "risk", "P1", "预测时点与术前住院天数", "outputs/selection_and_burden/FIELD_DICTIONARY.csv", "实际手术日期在更早的入院评分时点可能尚未确定。", "将含该派生字段的结果绑定既有术前评分条件，单列日历输入依赖。", "真实更早评分时点的字段可见性需要流程记录。", "scope_limited", "保留既有术前任务，不推演为任意提前时刻的同等表现。"),
        ("S10", "risk", "P1", "重复手术、配对与两线评价暴露", "outputs/evaluation/CONTEXTS.json|outputs/independent_verification/NUMERICAL_ACCEPTANCE.json", "每次手术是报告分母，抽样独立单位是医院内患者组；地理与时间线存在既有重叠及评价暴露。", "全部系统使用同患者抽样权重及每轮ceil容量，保留全部手术。完整术前、共同配对、原配对开发27分别登记。", "区间条件在锁定模型与观察到的医院构成上；两线分别呈现。", "controlled", "保留配对区间和运输范围，避免合并两线充作独立重复验证。"),
        ("S11", "risk", "P1", "多比较与损失界值", "outputs/summary/LOSS_MARGIN_ALL_K.csv|outputs/summary/JOINT_LOSS_MARGIN_ALL_K.csv", "所有K、参考模型及指标构成探索性路径；逐点95%区间共同满足判据不具有自动的联合95%覆盖。", "完整保留全网格，使用未舍入上界严格小于δ，记录阈值临床来源未知。", "0.5网格首个满足点随网格、模型和人群改变。", "claim_disposition", "将δ7限定为本版本K9、20%容量下两条逐点判据首个共同满足网格值。"),
        ("S12", "confirmed_error", "P2", "描述脚本的指标模块路径", "outputs/description_import_repair_v2/RECOVERY_ACCEPTANCE.json", "八张源侧描述表保存后，独立OOF摘要的模块导入路径缺失。", "在v2入口加入明确冻结模块路径，已有八表哈希完全相同，完成108个源OOF视图。", "原失败入口和表级修前哈希保留。", "resolved", "保留v2描述结果。"),
        ("S13", "confirmed_error", "P2", "规模图的说明与标签", "outputs/figure_visual_revision_v2/before/FIGURE_MANIFEST.json|outputs/figures/FIGURE_MANIFEST.json", "像素审读发现F3长纵轴需换行、oneSE虚线需标识、依赖计数需说明重新派生条件，F5色块判据说明需补齐。", "仅更新F3和F5的呈现，保留F1/F2/F4及全部数据。", "正式论文排版由写作所有者决定。", "resolved", "采用复核后的五图。"),
        ("S14", "risk", "P1", "当前规模证据与既有其他分析的模型版本", "CURRENT_DEPENDENCY_DISPOSITION.csv", "先前7/2、原临床九项、common6、POD1、LLM及SHAP各有自己的模型身份和来源。", "按本次核心规模研究交付范围登记依赖，原模型证据保留其身份；新增候选采用后据实际写作范围登记对应附件。", "当前新增候选的国内规模证据需保持该评价范围。", "scope_limited", "禁止把先前其他模型的解释、公共结果或工具验收直接归给新候选。"),
    ]
    issue_rows = []
    for row in issues:
        keys = ["issue_id", "fact_status", "severity", "affected_result", "evidence", "reason", "available_data_remedy", "residual_limit", "resolution_status", "conclusion_disposition"]
        issue_rows.append(dict(zip(keys, row)))
    pd.DataFrame(issue_rows).to_csv(OUT / "ISSUE_AND_REMEDIATION.csv", index=False)
    conclusions = [
        ("C01", "retain", "在同一源侧候选规则下，1至27项路径的54个固定K系统及324节点已完成。", "outputs/PREPARATION_ACCEPTANCE.json|outputs/FIT_AND_LOCK_ACCEPTANCE.json", "RF-RFE路径及既有有限候选池范围"),
        ("C02", "narrow", "源AP最大化对应地理27/时间12，oneSE规则对应7/2。", "outputs/summary/SOURCE_SELECTED_SIZE_RECOMMENDATIONS.csv", "按既有规则给出条件性规模选择；临床成本和损失偏好另列"),
        ("C03", "withdraw", "九项是唯一统计最优或临床最优规模；新RF-RFE九项解释原临床九项来源。", "outputs/selection_and_burden/CONTEXT_SELECTED_FEATURES.csv|outputs/TRAINING_SIZE_PATH.csv", "原九项和新九项分别报告"),
        ("C04", "narrow", "新九项与原临床九项、全27及术毕38的配对捕获差已量化。", "outputs/summary/NEW_NINE_DIRECT_PAIRED_COMPARISONS.csv", "主要20%比较的区间跨零，保留所有方向及临床损失敏感性"),
        ("C05", "retain", "时间maxAP12在留出20%容量捕获上出现不利结果。", "outputs/evaluation/PAIRED_DIFFERENCES.csv", "完整术前-8.318[-13.072,-3.565]/1000，评价暴露后探索性"),
        ("C06", "narrow", "九项折间平均Jaccard为地理0.804/时间0.920。", "outputs/selection_and_burden/FEATURE_STABILITY_BY_K.csv", "五个重叠训练情境的集合相似度"),
        ("C07", "narrow", "输入依赖与工作流代理揭示K和实际采集负担的差别。", "outputs/selection_and_burden/INPUT_DEPENDENCIES_AND_WORKFLOWS.csv", "九项在BMI/住院天数重新派生场景下的依赖并集为11，原有记录可复用；费用/工时/共享采血过程未知"),
        ("C08", "narrow", "本版新K9在20%容量的首个共同网格值为δ7。", "outputs/summary/JOINT_LOSS_MARGIN_ALL_K.csv", "严格逐点损失上界判据及0.5网格；临床可接受性未指定"),
        ("C09", "retain", "主要捕获/误报/漏诊比较保持患者组配对及同评估人数。", "outputs/evaluation/CONTEXTS.json|outputs/independent_verification/NUMERICAL_ACCEPTANCE.json", "固定模型条件区间，地理和时间分别呈现"),
        ("C10", "retain", "三KNN查询修复保留原拟合态和候选选择。", "outputs/knn_query_repair_v2/RECOVERY_ACCEPTANCE.json", "9折源资格及单条/批量/重载核验；原失败证据保留"),
        ("C11", "narrow", "给定参数概率分布下的方案一致性概率仍可按旧版本资源分析定义解释。", "../rfe_mainline_revision_20261116_v1/formal_v2/outputs/choice_consistency_current_v1/DEFINITION_ZH.md", "并列保留原选择时，最优集合成员概率对应一致性；真实医院分布需要流程数据。当前K路径的五折选择频率具有另一种描述范围。"),
    ]
    pd.DataFrame(conclusions, columns=["claim_id", "decision", "claim", "evidence", "scope"]).to_csv(OUT / "CONCLUSION_MATRIX.csv", index=False)
    numeric = read(ROOT / "outputs/independent_verification/NUMERICAL_ACCEPTANCE.json")
    points = pd.read_csv(ROOT / "outputs/evaluation/POINT_ESTIMATES.csv")
    differences = pd.read_csv(ROOT / "outputs/evaluation/PAIRED_DIFFERENCES.csv")
    summary = ROOT / "outputs/summary"
    report = ["# 完整输入规模研究的统计与科学审查", "", "本报告记录本次源代码、训练边界、结果、替代解释与实际像素审读。审读由本分析对话完成，另有写作侧独立重建回执。稿件编辑由既有写作所有者负责。", "", "## 完成范围", "", "在原纠正源及原患者组划分下，逐K统一核验11664个候选，形成324个选择节点、54个源OOF校准系统。22个精确匹配原raw拟合只读复用，302个必要raw模型完成拟合。6个源训练情境补齐K3至K1的RF路径，共12次选择器算子拟合。三个KNN对象的查询资格修复复用原状态，另9个源内层算子用于数值资格。", "", "每个固定K在各外层训练折独立选择字段、家族和参数，再由源外层OOF拟合最终校准和阈值。该身份与各外层K可变的oneSE流程分别保存。全部54锁均在目标评分前完成。", "", "完整术前评价为地理1159次手术/72事件、1149患者组和时间1683/66、1681组；共同配对为地理1158/72、1148组和时间1011/36、1009组。两线各有2000次医院内患者组重采样，所有系统共用同一抽样并每轮重排、ceil容量。原V16直接配对的180条重叠区间逐一重合。", "", "## 主要结果", "", "源AP最大化保留地理27项SGBT、时间12项样条LR；既有oneSE保留地理7项SGBT、时间2项NB。九项作为完整路径的作者追加节点保留。条件性规模选择取决于所用目标及规则。", "", "新RF-RFE九项的地理最终字段为Age、PreopHospitalDays、BMI、PreopHb、PreopAlb、PreopALT、PreopBUN、PreopCr、PreopGlucose；时间线用PreopWBC替代PreopALT。原临床九项为Age、PreopHb、PreopAlb、PreopBUN、PreopCr、Sex、Diabetes、Hypertension、HeartDisease。", "", "下表为20%相同评估人数下每1000次手术的捕获差。区间为逐点95%医院内患者组配对bootstrap。", "", "| 人群 | 比较 | 地理差值及95%CI | 时间差值及95%CI |", "|---|---|---|---|" ]
    for scope, label in [("preop", "完整术前"), ("common_paired", "共同配对")]:
        refs = ["original_nine", "original_full27"] + (["original_endop38"] if scope == "common_paired" else [])
        names = {"original_nine": "原临床九项", "original_full27": "原完整术前27", "original_endop38": "原术毕38"}
        for ref in refs:
            values = []
            for line in ["geography", "temporal"]:
                row = differences.loc[(differences.line == line) & (differences.scope == scope) & (differences.model == "K09") & (differences.reference == ref) & (differences.metric == "capacity20_captured_per1000")].iloc[0]
                values.append(f"{row.estimate:.3f} [{row.lower95:.3f}, {row.upper95:.3f}]")
            report.append(f"| {label} | 新K9减{names[ref]} | {values[0]} | {values[1]} |")
    report += ["", "主要新九项20%捕获比较的区间包含零。完整术前的新K9减原临床九项AUROC差为地理0.00864[-0.02689,0.04674]、时间-0.04812[-0.10955,0.01069]；AP差为-0.00765与-0.02676，Brier差为0.001614与0.000355，三类区间均包含零。主要捕获与整体排序/概率质量分别报告，完整原值及全部差值保存在配对表。保持点差和区间能够支持具体权衡讨论。临床等效性需要一个有临床依据的可接受损失界值。原临床九项的完整地理术前捕获32例、共同配对33例，来源于不同名单下相同232名评估容量的重新排序；两人群分别呈现。", "", "时间源AP最优12项在完整术前20%容量捕获24/66，原27为38/66，差-8.318/1000，95%CI[-13.072,-3.565]；共同配对为16/36和24/36，差-7.913[-12.871,-1.978]。该不利结果完整保留。规模路径同时改变家族、参数及具体字段，模型复杂度、开发选择变动和人群差异均能解释部分变化。现有数据支持评价整套源选定流程。", "", "## 选择变动与采集依赖", "", "新九项的五个外层训练集合有10对比较，平均Jaccard为地理0.803636、时间0.920000。oneSE五折规模地理为1、6、2、7、9，时间为1、1、5、2、5，展示选择规则在训练重划分后的变动。训练集重叠和固定K约束需与这些描述同时解释。", "", "两线新九项在从身高体重重新计算BMI、从两日期重建术前住院天数的场景下，依赖并集均为11。当前源同时包含原已记录值及授权纠正值；BMI和术前住院天数可直接复用时，实际边际采集过程有差异。27字段均已绑定源列/标题、纠正输入SHA、数值单位或类别编码、术前任务依据、实际时钟未知项和条件性采集依赖。体重减轻的历史回看期、ASA源码5的明确释义、实验室结果发布时钟保持未知。WBC/Hb可能共享血常规，生化指标也可能共享采血或面板。工作流类别、字段数和依赖数共同作为负担代理，实际费用、人员时间、回报时点与可替代性保持未知。", "", "## 损失界值与概率解释", "", "全部K保留δ0至10、步长0.5的性能损失敏感性。新K9的20%完整术前损失上界为地理6.902651、时间4.756243/1000；共同配对为6.896700、6.937562/1000。两个人群分别的首个共同网格值均为7。这里表示两条逐点区间判据同时满足；其临床可接受性尚无指定值。完整其他K路径同表交付，因此该数值也不赋予九项唯一性。", "", "此前资源分析中的方案一致性概率按预设成本参数分布积分，并分列唯一最优、最优集合成员及预算可行性。并列时保留原选择，则原方案属于最优集合的概率对应保持一致的概率。当前五折字段选择频率表达训练重划分变动，两者的条件与分母分别登记。", "", "## 独立复核与整改", "", f"本分支独立核对{numeric['independent_scalar_checks']}个关键数值、{numeric['independent_calibration_checks']}个校准诊断量及{numeric['training_and_lock_checks']}项训练/锁检查，最大关键指标差{numeric['maximum_key_metric_difference']:.3e}。主要指标的全部2000次重采样均独立复算。校准诊断使用不同GLM实现核对每个模型的点值及抽样0、999、1999，其余重复仍由原生冻结诊断实现计算。", "", "写作侧另以独立患者分组算法重建四个权重银行和6144000个指标，最大差2.22e-15，并完成3840个点值及双概率视图库核对。它的校准拟合范围由本分支补充核验。14项问题的证据、状态、影响、修复与残余限制见台账，11项主张见保留/收窄/撤回矩阵。", "", "## 可保留的研究用途", "", "本轮将离散的九项、27项和术毕38项对比扩展为统一选择规则下的完整术前规模路径，并同时交付源侧选择变动、实际输入依赖和同患者临床捕获差。该证据可以支持有条件的规模选择与工作流讨论，也显示开发AP最优和目标人群捕获表现存在不一致。临床推荐规模仍需结合实际采集条件和可接受捕获损失。", "", "V16编辑基线、原模型及既有7/2、common6、POD1、LLM与解释证据保留其身份。新增K路径的后续公共、解释、资源政策及工具适配按实际采用的模型版本登记。当前交付是本次完整规模研究的分析与审查材料。"]
    (OUT / "REVIEW_REPORT_ZH.md").write_text("\n".join(report) + "\n")
    review = {"status": "ACTUAL_STATISTICAL_SCIENTIFIC_AND_REMEDIATION_REVIEW_COMPLETED", "reviewer": "Analysis-owner Codex thread01a170c0-3584-74e2-b44c-4d0711ee1860", "reviewed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "protocol_sha256": PROTOCOL_SHA, "rules_actually_loaded": ["nature-statistics entry, common-failure-modes, reviewer-checklist", "rw-research-referee entry, standalone, method, standards, acceptance", "phd-skills entry and experiment-design fixed source; inherited evidence discipline"], "review_sequence": ["source/code/training/calibration/patient-paired numeric review", "manual strongest-claim and alternative-explanation review", "KNN/import/display remediation recheck and conclusion dispositions"], "actual_materials": ["324 candidate selections and source score reconstruction", "54 locks and fixed-K OOF boundaries", "all K paired points/intervals and original reference reconciliation", "source selection and input-dependency tables", "all5 rendered figures inspected at actual pixels", "versioned KNN and import corrections", "independent numerical checks and writing-owner reconstruction"], "issues": len(issues), "conclusions": len(conclusions), "retained": sum(x[1] == "retain" for x in conclusions), "narrowed": sum(x[1] == "narrow" for x in conclusions), "withdrawn": sum(x[1] == "withdraw" for x in conclusions), "remaining_conclusion_limits": ["past evaluation exposure and exploratory scope", "unknown clinical acceptable loss and actual acquisition cost", "overlapping5-fold selection descriptors", "pointwise rather than simultaneous path intervals", "subsequent candidate-specific dependency adoption by writing scope"], "external_clinical_or_ethics_signoff": None, "code_checks_used_as_scientific_judgment": False, "scientific_reasoning_source": "Manual source/results/code/figure audit documented in report and issue/claim tables.", "files": {name: e.sha(OUT / name) for name in ["REVIEW_REPORT_ZH.md", "ISSUE_AND_REMEDIATION.csv", "CONCLUSION_MATRIX.csv"]}}
    write(OUT / "SCIENTIFIC_REVIEW.json", review)
    print(json.dumps({"issues": len(issues), "conclusions": len(conclusions)}))


if __name__ == "__main__":
    main()

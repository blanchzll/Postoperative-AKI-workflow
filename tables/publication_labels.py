"""Translate a copy of two workbooks. Preserve every numeric cell and every formula."""
from pathlib import Path
from zipfile import ZipFile
from xml.dom import minidom
import re,copy
names="""入选与采样|Eligibility and sampling
全部字段|All predictors
全部留出|All holdouts
全部配对区间|All paired intervals
内层候选参数选择|Inner parameter selection
固定名额|Fixed capacity
开发及留出划分|Development and holdout
开发汇总|Development summary
开发逐折|Development by fold
开发阈值下的计数|Development threshold counts
指标区间|Metric intervals
逐项拟合参数|Fitted parameters
配对差值|Paired differences
阅读顺序|Guide
主分析内层分割|Main inner splits
主分析外层验证|Main outer validation
主分析性能区间|Main performance intervals
主分析校准|Main calibration
主分析留出性能|Main holdout performance
候选算法均值与SD|Candidate means and SD
候选算法逐折|Candidates by fold
冻结内层选模|Locked inner selection
冻结来源|Archived source
冻结模型身份|Locked model identity
字段字典|Variable dictionary
导读 & sources|Guide and sources
工作表|Worksheet
数据行数|Data rows
术前冻结留出|Locked preoperative holdout
术前固定名额逐折|Preoperative quotas by fold
观测名单汇总|Observed list counts
配对与结局|Paired eligibility and outcomes
阅读要点及口径|Definitions and interpretation
ASA分级|ASA physical status class
体重|Weight
体重减轻（负值表示增加）|Weight loss (negative values indicate weight gain)
其他恶性肿瘤史|History of another malignancy
内科合并症|Medical comorbidity
吸烟史|Smoking history
年龄|Age
心脏病|Heart disease
性别|Sex
手术方式|Surgical approach
手术时长|Operation duration
新辅助化疗|Neoadjuvant chemotherapy
既往腹部手术史|Previous abdominal surgery
术中出血量|Intraoperative blood loss
术中利尿剂|Intraoperative diuretics
术中右旋糖酐|Intraoperative dextran
术中明胶类胶体|Intraoperative gelatin colloid
术中红细胞输注量|Intraoperative red cell transfusion volume
术中羟乙基淀粉|Intraoperative hydroxyethyl starch
术中血浆|Intraoperative plasma
术中血管活性药|Intraoperative vasoactive medication
术中输液量（不含血制品）|Intraoperative fluid volume (excluding blood products)
术前ALT|Preoperative alanine aminotransferase
术前住院日|Preoperative hospital stay
术前尿素氮|Preoperative blood urea nitrogen
术前白细胞|Preoperative white cell count
术前白蛋白|Preoperative albumin
术前肌酐|Preoperative creatinine
术前血糖|Preoperative blood glucose
术前血红蛋白|Preoperative haemoglobin
糖尿病|Diabetes
肿瘤分组|Tumour group
肿瘤部位|Tumour site
脑血管病|Cerebrovascular disease
身高|Height
饮酒史|Alcohol use
高血压|Hypertension""".splitlines()
mapping=dict(line.split('|',1) for line in names)
prefixes={
'以 POD1 实际':'Eligibility began with a measured POD1 creatinine. Values were required at baseline, on POD1 and on POD2 or POD3. On POD1, the creatinine-to-baseline ratio had to be <1.5 and the absolute rise <26.5 μmol/L. The endpoint was a measured POD2 or POD3 creatinine ≥1.5 times baseline. Only the day of measurement was available.',
'全部符合条件':'The primary contrast compared Brier scores for the 27- and 29-variable ridge models across all eligible operations. The paired population with intraoperative data also allowed a comparison of 27, 38 and 40 variables. All five models were trained for the subsequent creatinine outcome.',
'固定名额表为':'Fixed-capacity results use the prespecified ridge model. Lower Brier scores indicate better performance. The holdout, interval and paired-difference worksheets also contain other candidates. Development estimates condition on fixed configurations. The two series may overlap and their event counts are reported separately.',
'在地理与时间':'In each geographic or temporal development series, five outer and three inner folds grouped by patient were used for tuning. Parameters were selected by average precision from pooled inner out-of-fold predictions. The all-operation models evaluated ridge logistic regression, random forest, XGBoost and stacking. Ridge logistic regression was prespecified for the paired models.',
'地理系列用':'CART imputation in the geographic series and Bayesian imputation in the temporal series were fitted on the training partition (five iterations, seed 42). Creatinine endpoints used measured values. The most frequent parameter choice across five outer folds was retained, with ties resolved by lexical candidate ID.',
'校准用按患者':'A logistic calibrator was fitted to out-of-fold scores from three patient-grouped folds. For stacking, base-learner predictions were regenerated within each calibration training fold and combined by standardisation and L2 logistic regression.',
'自建模型开发':'The model development archive contains code, predictors, candidate configurations, development folds and frozen evaluation outputs. Fold-level AUROC, AP and Brier scores were recomputed from the calibrated scores. Other metrics use the archived summaries.',
'院内按患者':'Paired bootstrap resampling used patient groups within hospitals (2,000 replicates, seed 20261017). Lists were rebuilt from the fitted scores in each replicate. The number of valid replicates is reported for each metric.',
'S11 对应':'Assessment lists for figure S11. The two 27-variable models were trained in the full preoperative and paired cohorts, respectively.',
'S12 对应':'Figure S12 uses fold-specific counts for 9 and 27 variables at a 20% quota, with the same development folds as the preceding probability-performance worksheet.',
'主分析固定':'Intervals conditional on the fitted main-analysis scores.',
'主分析岭':'Main-analysis ridge regression: discrimination, calibration, event counts and selection overall and by hospital.',
'各内层':'Operation and event counts in each inner training and validation hospital.',
'各院名单':'Hospital-specific lists and assessment fractions reconstructed from frozen holdout scores.',
'各院满足':'Counts and events among eligible and ineligible paired operations by hospital.',
'同一字段':'The same input count can lead to different fitted models across cohorts or series. The 38-variable model used logistic regression in the geographic series and a three-member voting ensemble in the temporal series.',
'地理与时间开发':'Geographic and temporal development series, four input sets and 11 algorithm families. The five-fold results and their means and SDs cover AUROC, average precision and Brier score.',
'按外折':'Inner selection of the input branch and algorithm and the corresponding outer-fold performance. Fold selections and final locked models are listed separately.',
'留出医院':'Held-out hospital, training and validation operations and events, patient grouping, selected parameter and inner log loss.',
'逐字段':'Units, permitted codes and input sets for each predictor.',
'预测风险分组':'Groups of predicted risk, observed proportions and intervals.'}
def tr(t):
 if not re.search('[一-龥]',t):return t
 if t in mapping:return mapping[t]
 if ' / ' in t:return t.split(' / ')[-1].capitalize()
 if t.startswith('复现附件/'):return t  # exact archive member path
 if t.startswith('{'):
  for a,b in [('否','No'),('是','Yes'),('女','Female'),('男','Male'),('结直肠','Colorectal'),('胃','Stomach'),('结肠','Colon'),('直肠','Rectum'),('中转开腹','Converted to open'),('开腹','Open'),('腹腔镜','Laparoscopic'),('源编码','Source code '),('机器人（原文本）','Robotic (source text)'),('混合方式（原文本）','Mixed approach (source text)')]:t=t.replace(a,b)
  return t
 for prefix,english in prefixes.items():
  if t.startswith(prefix):return english
 raise ValueError(t)
def translate(src,dest):
 with ZipFile(src) as z,ZipFile(dest,'w') as o:
  for item in z.infolist():
   raw=z.read(item)
   if item.filename in ['xl/workbook.xml','xl/sharedStrings.xml'] or re.fullmatch(r'xl/worksheets/sheet\d+\.xml',item.filename):
    dom=minidom.parseString(raw); dirty=False
    for n in dom.getElementsByTagName('sheet'):
     name=n.getAttribute('name');new=tr(name)
     if name!=new:n.setAttribute('name',new);dirty=True
    for n in dom.getElementsByTagName('t'):
     if not n.firstChild:continue
     name=n.firstChild.data;new=tr(name)
     if new!=name:n.firstChild.data=new;dirty=True
    if dirty:raw=dom.toxml(encoding='utf-8')
   o.writestr(copy.copy(item),raw)
 with ZipFile(src) as a,ZipFile(dest) as b:
  assert b.testzip() is None
  for n in a.namelist():
   if n.startswith('xl/worksheets/sheet') and n.endswith('.xml'):
    def vals(z):
     d=minidom.parseString(z.read(n))
     return [(c.getAttribute('r'),c.getAttribute('t'),[(e.tagName,e.firstChild.data if e.firstChild else '') for e in list(c.childNodes) if getattr(e,'tagName','') in ('v','f')]) for c in d.getElementsByTagName('c')]
    assert vals(a)==vals(b)
 return dest

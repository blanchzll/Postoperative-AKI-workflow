from pathlib import Path
import csv,io,json,hashlib,re
from zipfile import ZipFile,ZIP_DEFLATED
from collections import Counter
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import os
root=Path(__file__).resolve().parents[1]
out=Path(os.getenv('AKI_REPLAY_OUTPUT',root/'outputs'))/'tables'
out.mkdir(parents=True,exist_ok=True)
archive=root/'aggregate/POD1'
fit=archive/'design'; ev=archive/'evaluation'; dev=archive/'development'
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
for f in sorted((archive/'tuning').glob('*/development/*/*/*/tuning.json')):
 line,_,branch,outer,family,_=f.relative_to(archive/'tuning').parts
 j=js(f)
 for entry in j.get('candidate_scores',[]):
  tuning.append(dict(line=line,branch=branch,outer=outer,family=family,candidate=entry['candidate'],inner_AP=entry['inner_AP'],selected=entry['candidate']==j['selected']))
assert len(tuning)==360 and sum(r['selected'] for r in tuning)==90
tab('内层候选参数选择',tuning)
config=rows(dev/'fixed_parameters_by_fit.csv')
fold=rows(dev/'development_folds.csv')
allpts=rows(ev/'ALL_POINT_ESTIMATES.csv')
lr=rows(ev/'PRESPECIFIED_LR_POINTS.csv')
assert len(fold)==110 and len(allpts)==22 and len(config)==132
counts=[{k:r[k] for k in ('context','model','n','events','capacity20_reviewed_n','capacity20_captured_n','capacity20_missed_n','AUROC','AP','Brier')} for r in lr]
assert [int(r['capacity20_captured_n']) for r in counts[:6]]==[5,4,6,3,3,5]
for name,data in [('固定名额',counts),('配对差值',rows(ev/'KEY_PAIRED_DIFFERENCES.csv')),('入选与采样',rows(dev/'sampling_eligibility_by_hospital.csv')),('开发及留出划分',rows(fit/'PARTITION_COUNTS.csv')),('全部字段',fields),('逐项拟合参数',config),('开发逐折',fold),('开发汇总',unfold('CONDITIONAL_FIXED_CHOICE_INTERNAL_POINTS.csv')),('全部留出',allpts),('指标区间',unfold('INTERVALS.csv')),('全部配对区间',unfold('PAIRED_DIFFERENCES.csv')),('开发阈值下的计数',unfold('TRAINING_THRESHOLD_COUNTS.csv'))]:tab(name,data)
book=out/'T19.xlsx';wb.save(book); wb.close()
wb=load_workbook(book,read_only=True);assert wb['全部留出'].max_row==23; wb.close()

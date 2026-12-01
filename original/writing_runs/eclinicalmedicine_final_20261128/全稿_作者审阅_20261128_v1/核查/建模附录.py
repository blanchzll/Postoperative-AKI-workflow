from pathlib import Path
import csv,io,json,hashlib,re
from zipfile import ZipFile
from collections import Counter
from openpyxl import Workbook, load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font,PatternFill,Alignment
p=Path(__file__).resolve().parent;out=p.parent; parent=out.parent
r=parent/'AKI_Lancet_Figure_Package_20261128_R5';t=parent/'AKI_Lancet_Figure_Package_20261128_template_R3/tables'
a=parent.parents[1]/'correction_runs/full_data_20261025_postslot/outputs'
cal=a/'ensemble_calibration_20261020_v1/calibrated_internal'
def rows(s):return list(csv.DictReader(io.StringIO(s)))
def read(f):return rows(f.read_text(encoding='utf-8-sig'))
wb=Workbook();wb.remove(wb.active); m=wb.create_sheet('导读 & sources');m.append(['工作表','阅读要点及口径','冻结来源','数据行数'])
def val(x):
 if isinstance(x,str) and re.fullmatch(r'-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',x):return float(x) if any(c in x for c in '.eE') else int(x)
 return x
def add(name,d,desc,src):
 assert len(d)>0
 ws=wb.create_sheet(name);ws.append(list(d[0]))
 for row in d:ws.append([val(x) for x in row.values()])
 m.append([name,desc,src,len(d)])
 return ws
def fmt(w):
 for ws in w:
  ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
  for c in ws[1]:c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='00468B')
  for col in ws.columns:
   width=max(len(str(c.value or '')) for c in col[:45])
   ws.column_dimensions[col[0].column_letter].width=min(72,max(13,width+3))
   for c in col[1:]:
    if c.data_type=='n' and type(c.value)==float:c.number_format='0.0000'
def source(name):return z.read(name).decode('utf-8-sig')
with ZipFile(r/'data/SUPPLEMENT_DATA.zip') as z:
 def zz(f):return rows(source(f))
 sets=[('主分析外层验证','S05/IECV_FOLDS.csv','留出医院、训练及验证手术与事件数、患者分隔、选中的参数、内层对数损失。',lambda x:x['model']=='ridge'),('主分析内层分割','S05/FORENSIC_IECV_INNER_COUNTS.csv','各内层训练和验证医院的手术及结局数。',lambda x:True),('主分析留出性能','S11/CHINA_METRICS.csv','主分析岭回归。按总体与医院给出区分度、校准、事件数及入选结果。',lambda x:x['model']=='ridge'),('主分析性能区间','S11/PERFORMANCE_INTERVALS.csv','主分析固定评分条件下的区间。',lambda x:x['source']=='China' and x['view']=='ridge_heldout'),('主分析校准','S11/CHINA_CALIBRATION.csv','预测风险分组与观察比例、区间。',lambda x:x['model']=='ridge'),('配对与结局','S01/FORENSIC_CHINA_SELECTION.csv','各院满足配对条件和未满足条件的人数及事件。',lambda x:True)]
 for name,f,desc,pred in sets:
  d=[x for x in zz(f) if pred(x)]
  if name=='主分析外层验证':
   assert Counter((x['cohort'],x['width']) for x in d)=={('full','9'):5,('full','27'):5,('paired','9'):4,('paired','27'):4,('paired','38'):4}
  add(name,d,desc,f)
add('字段字典',read(parent/'方法与复现_20261128_v1/复现附件/规则/VARIABLE_DICTIONARY.csv'),'逐字段单位、允许编码和输入路线。','复现附件/规则/VARIABLE_DICTIONARY.csv')
locks=[]
for line in ('geography','temporal'):
 for cohort,stage,branch in [('preop','preop','compact'),('preop','preop','full'),('paired','preop','full'),('paired','endop','full')]:
  f,=(a/'model_lock_20261022_v1/locked_routes'/line/cohort/stage/branch/'champion').glob('*/MODEL_LOCK.json')
  d=json.loads(f.read_text())
  locks.append(dict(series=line,training_population=cohort,time_point=stage,branch=branch,inputs=d['actual_input_count'],learner=d['family'],members=' | '.join(d['members']),training_n=d['training_n'],fields=' | '.join(d['input_columns'])))
add('冻结模型身份',locks,'同一字段数在不同训练队列或系列中可选中不同模型。38项地理系列为逻辑回归，时间系列为三成员投票。','model_lock_20261022_v1/locked_routes/*/MODEL_LOCK.json')
mfull={'preop/preop/compact':9,'preop/preop/full':27,'paired/preop/full':27,'paired/endop/full':38}
for name,f in [('候选算法逐折','CALIBRATED_ELEVEN_FAMILY_FOLD_METRICS.csv'),('候选算法均值与SD','CALIBRATED_ELEVEN_FAMILY_SUMMARY.csv')]:
 d=[dict(input_count=mfull[k],**x) for x in read(cal/f) if (k:='/'.join(x[n] for n in ['cohort','stage','branch'])) in mfull]
 assert len(d)==(440 if '逐折' in name else 88)
 add(name,d,'地理与时间开发系列 × 四条输入路径 × 11 个算法家族。逐折表为 5 折，均值与SD为开发折汇总；指标为 AUROC、平均精确率及 Brier。',f)
add('冻结内层选模',read(cal/'INNER_SELECTED_CALIBRATED_PROCEDURE_FOLD_METRICS.csv'),'按外折列出内层选中的分支、算法及相应外层表现。选中过程和最终锁定模型是两种记录。','INNER_SELECTED_CALIBRATED_PROCEDURE_FOLD_METRICS.csv')
add('术前固定名额逐折',read(r/'V16/data/candidate_folds.csv'),'S12 对应的 9、27 项按前20%逐折计数，与前一表的概率预测性能共用开发折。','R5/V16/data/candidate_folds.csv')
add('术前冻结留出',read(r/'V16/data/heldout_metrics.csv'),'S11 对应的评估名单。完整术前与配对训练的 27 项分别列出。','R5/V16/data/heldout_metrics.csv')
add('观测名单汇总',read(r/'data/centre_lists.csv'),'各院名单与评估比例，由冻结的留出评分重建。','R5/data/centre_lists.csv')
fmt(wb);wb.save(out/'建模与验证附录.xlsx')
wb2=Workbook();m2=wb2.active;m2.title='Index';m2.append(['table','title','frozen_source','rows'])
cat=json.loads((t/'catalogue.json').read_text())
assert len(cat)==17
for name,meta in cat.items():
 d=read(t/(name+'.csv'));assert len(d)==meta['rows'];m2.append([name,meta['title'],meta['source'],len(d)]);s=wb2.create_sheet(name);s.append(list(d[0]))
 for row in d:s.append([val(x) for x in row.values()])
fmt(wb2);wb2.save(out/'附表_T01–T17.xlsx')
for f,n in [('附表_T01–T17.xlsx',18),('建模与验证附录.xlsx',len(wb.sheetnames))]:
 q=load_workbook(out/f,read_only=True);assert len(q.sheetnames)==n;q.close()
print('workbooks verified',len(d),len(wb.sheetnames),len(wb2.sheetnames))

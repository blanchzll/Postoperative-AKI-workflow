from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import csv,json,hashlib,math,re
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,Alignment,PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.dimensions import ColumnDimension
root=Path(__file__).resolve().parents[1]
src=root.parents[2]/'correction_runs/full_data_20261025_postslot/outputs/published_benchmark_comparison_20261024_v1'
pname='附表_T18_既往临床评分.xlsx'
names=['ANALYSIS_CONTRACT.json','MODEL_MAPPING_LOCK.json','COHORT_FLOW.csv','POINT_ESTIMATES.csv','INTERVALS.csv','PAIRED_DIFFERENCES.csv']
contract=json.loads((src/names[0]).read_text())
def records(f):return list(csv.DictReader((src/f).open()))
points={(x['context'],x['model']):x for x in records('POINT_ESTIMATES.csv')}
diff={(x['context'],x['comparison'],x['metric']):x for x in records('PAIRED_DIFFERENCES.csv')}
def count(x):return int(float(x))
def result(ctx,our,pub,f):
    a,b=points[ctx,our],points[ctx,pub]
    key=f'capacity{f}_captured_n';rev=f'capacity{f}_reviewed_n'
    v=diff[ctx,our+' MINUS '+pub,key]
    n,e,k,t,u=[count(x) for x in (a['n'],a['events'],a[rev],a[key],b[key])]
    assert (n,e,k)==tuple(count(b[x]) for x in ('n','events',rev))
    assert k==math.ceil(n*f/100) and t-u==count(v['estimate']) and count(v['valid_replicates'])==2000
    return [n,e,k,t,u,count(v['estimate']),count(v['lower95']),count(v['upper95'])]
wb=Workbook();ws=wb.active;ws.title='T18'
headers=['Published score','Holdout','Frozen study score','Review fraction','Eligible operations','AKI cases','Selected per list','AKI on study list','AKI on published-score list','Difference in cases¹','95% CI lower','95% CI upper']
ws.merge_cells('A1:L1');ws['A1']='Supplementary table T18. Subsequent AKI cases at matched review capacity'
ws.append(headers)
for f in (20,10):
 for ctx in ['SIM_geography','SIM_temporal','Chen_geography','Chen_temporal']:
    sim=ctx.startswith('SIM')
    our,pub=('our_endop_cal','SIM_original_2009') if sim else ('our_full_preop_carryforward_cal','Chen_Table4_ordinal_score')
    ws.append(['SIM-AKI' if sim else 'Chen, table 4',ctx.split('_')[1].title(),'38-variable surgery-end' if sim else '27-variable preoperative, carried forward',f/100]+result(ctx,our,pub,f))
for row in range(3,11):ws.cell(row,4).number_format='0%'
assert list(ws.values)[2][-5:]==(36,28,8,1,16)
assert list(ws.values)[3][-5:]==(19,16,3,-2,7)
assert list(ws.values)[4][-5:]==(3,6,-3,-4,0)
assert list(ws.values)[5][-5:]==(4,5,-1,-4,4)
ws.freeze_panes='E3';ws.auto_filter.ref='A2:L10';ws.row_dimensions[2].height=47
notes=['¹ Difference = cases on the study list minus cases on the published-score list. Counts are operations followed by recorded AKI of any stage. Percentile intervals are paired, conditional on fixed predictions and unadjusted for multiple comparisons.',
'Both models were evaluated on the same eligible operations within each geographic or temporal holdout. The two holdouts were analysed separately. Trial outcomes, staff time and the union of preoperative and handover lists were not evaluated here.',
'SIM-AKI used the published multinomial formula mapped to available fields, with the 2009 CKD-EPI equation for the main analysis. For Chen, the published table 4 coefficients rank eligible operations in patients aged ≥60 years with documented open surgery. See Methods and sources for all mappings.',
'Additional formula variants, compact preoperative models, and the frozen aggregate results are available on the other sheets.']
for i,n in enumerate(notes,12):
 ws.merge_cells(start_row=i,start_column=1,end_row=i,end_column=12);ws.cell(i,1,n).alignment=Alignment(wrap_text=True,vertical='center');ws.row_dimensions[i].height=36
s=wb.create_sheet('Methods and sources');s.append(['Item','Specification'])
spec=[('Outcome','Recorded postoperative AKI of any stage in the Chinese evaluation cohort. Ascertainment and reference creatinine windows differ from the published derivations.'),
('Selection','Each holdout and score was ranked separately. Select ceil(q × eligible operations). Stable ties use descending score followed by the fixed patient-group hash and operation row key.'),
('Uncertainty','2,000 paired bootstrap draws of patient groups within hospitals, using the same draw for both scores. Percentile intervals, seed 20261017.'),
('SIM-AKI population','Observed complete required fields; 0 < baseline creatinine < 176.8 µmol/L; eGFR ≥30 mL/min/1.73 m² using both 2009 and 2021 CKD-EPI.'),
('SIM-AKI inputs','Actual operation duration (hours), red blood cell transfusion, recorded sex, age, diabetes and ASA ≥3. Elective cases, cancer and major abdominal surgery were coded 0, 1 and 1 for emergency, cancer and major abdominal surgery, respectively.'),
('SIM-AKI mappings','Albumin <35 g/L; anaemia defined operationally by haemoglobin <130 g/L in men or <120 g/L in women. Original formula with 2009 eGFR without a Black race coefficient; 2021 equation sensitivity on the identical eligible subset. Development-only recalibrations are additional variants.'),
('Chen population and mappings','Age ≥60; explicitly open approach; observed age, sex, haemoglobin, albumin, diabetes and hypertension. Pneumoperitoneum time set to zero for confirmed open procedures. Age-adjusted Charlson index ≥4 treated as constant given age and index malignancy. Anaemia uses the sex-specific thresholds above; low protein mapped to albumin <35 g/L.'),
('Chen interpretation','Published table 4 coefficients used for ordinal ranking. No published intercept was available for this reconstruction. Probability calibration of the reconstructed Chen score was therefore not evaluated.'),
('Source of current models','Frozen geographic and temporal models. For SIM-AKI the comparator is the 38-variable surgery-end model; for Chen the primary comparator is the full preoperative score carried forward. These holdouts are distinct analyses from the main nested centre-holdout ridge evaluation.'),
('Published SIM-AKI','https://pubmed.ncbi.nlm.nih.gov/42363648/'),('Published Chen model','https://pubmed.ncbi.nlm.nih.gov/42168064/')]
for a,b in spec:s.append([a,b])
for name in names:s.append([name,'Frozen source SHA-256: '+hashlib.sha256((src/name).read_bytes()).hexdigest()])
s.column_dimensions['A'].width=32;s.column_dimensions['B'].width=98;s.freeze_panes='B2'
for row in range(2,s.max_row+1):
 s.cell(row,2).alignment=Alignment(wrap_text=True,vertical='center');s.row_dimensions[row].height=50 if row<=10 else 31
for sh,f in [('Cohort flow','COHORT_FLOW.csv'),('Frozen point estimates','POINT_ESTIMATES.csv'),('Paired differences','PAIRED_DIFFERENCES.csv'),('Single-score intervals','INTERVALS.csv')]:
    w=wb.create_sheet(sh);rd=records(f);w.append(list(rd[0]))
    for row in rd:w.append([None if v=='' else float(v) if re.fullmatch(r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?',v) else v for v in row.values()])
    for i,name in enumerate(rd[0],1):w.column_dimensions[get_column_letter(i)].width=68 if name in ('model','comparison') else max(17,min(36,len(name)+2))
    w.freeze_panes='C2';w.auto_filter.ref=w.dimensions
for i,width in enumerate((18,15,29,11,13,11,12,13,17,14,12,12),1):ws.column_dimensions[get_column_letter(i)].width=width
for row in range(3,11):
 ws.row_dimensions[row].height=32
 for cell in ws[row]:cell.alignment=Alignment(wrap_text=True,vertical='center')
for sheet in wb:
 for cell in sheet[2 if sheet==ws else 1]:
    cell.fill=PatternFill('solid',fgColor='00468B');cell.font=Font(name='Calibri',bold=True,color='FFFFFF',size=11);cell.alignment=Alignment(wrap_text=True,vertical='center')
ws['A1'].font=Font(name='Calibri',bold=True,color='00468B',size=15)
ws.row_dimensions[1].height=29;ws.sheet_view.showGridLines=False;ws.print_area='A1:L15';ws.page_setup.orientation='landscape';ws.page_setup.paperSize=ws.PAPERSIZE_A3;ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=1;ws.sheet_properties.pageSetUpPr.fitToPage=True
wb.save(root/pname);wb.close()
w=load_workbook(root/pname,read_only=True,data_only=True);assert w['T18']['J3'].value==8 and w['T18']['J6'].value==-1;w.close()
f=root/'方法_复现附件.zip';tmp=f.with_suffix('.tmp.zip');prefix='复现附件/既往临床评分/'
with ZipFile(f) as old,ZipFile(tmp,'w',ZIP_DEFLATED) as new:
 for member in old.infolist():
    if not member.filename.startswith(prefix):new.writestr(member,old.read(member.filename))
 for file in names:new.write(src/file,prefix+file)
with ZipFile(tmp) as check:assert check.testzip() is None and all(check.read(prefix+n)==(src/n).read_bytes() for n in names)
tmp.replace(f)


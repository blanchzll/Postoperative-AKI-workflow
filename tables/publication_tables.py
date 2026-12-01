"""Assemble the publication workbooks from the replayed tables and compare their cells."""
from pathlib import Path
import os, csv, math, sys
from openpyxl import load_workbook
from itertools import zip_longest
from publication_labels import translate
root=Path(__file__).resolve().parents[1]
output=Path(os.environ['AKI_REPLAY_OUTPUT'])
target=output/'publication_tables'
target.mkdir(exist_ok=True)
sources=output/'tables'
from format_tables import format_table
template=root/'frozen_tables'
name='Tables_T01-T17.xlsx'
book=load_workbook(template/name)
def same(a,b):
    if a==b:return True
    if a in ('',None) and b in ('',None):return True
    try:return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12)
    except (TypeError,ValueError):return False
for n in range(1,18):
    sheet=book[f'T{n:02d}']
    with (sources/(sheet.title+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.reader(f))
    assert len(rows)==sheet.max_row
    for i,row in enumerate(rows,1):
        assert len(row)==sheet.max_column
        for j,raw in enumerate(row,1):
            c=sheet.cell(i,j)
            assert same(c.value,raw),(sheet.title,i,j,c.value,raw)
            if isinstance(c.value,(float,int)) and raw:
                c.value=int(raw) if raw.lstrip('-').isdigit() else float(raw)
            elif c.value is not None:
                c.value=raw
book.save(target/name);book.close()
translate(sources/'T19.xlsx',sources/'T19_en.xlsx')
for src,dest in [('T18.xlsx','Table_T18_published_scores.xlsx'),('T19_en.xlsx','Table_T19_POD1.xlsx')]:
    format_table(sources/src,target/dest)
for f in sorted(template.glob('*.xlsx')):
    a=load_workbook(f,read_only=True);b=load_workbook(target/f.name,read_only=True)
    assert a.sheetnames==b.sheetnames
    for x,y in zip(a,b):
        assert (x.max_row,x.max_column)==(y.max_row,y.max_column)
        for i,(u,v) in enumerate(zip(x.values,y.values),1):
            assert len(u)==len(v) and all(same(m,n) for m,n in zip(u,v)),(f.name,x.title,i,u,v)
    a.close();b.close()


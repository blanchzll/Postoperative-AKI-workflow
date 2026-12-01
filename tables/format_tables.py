"""Format workbook copies and verify every underlying cell via openpyxl (analysis environment)."""
from pathlib import Path
from copy import copy
import argparse, json, re
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

def format_table(src,dest):
    w=load_workbook(src)
    for sheet in w:
        hdr=2 if sheet.title=='T18' else 1
        sheet.sheet_view.showGridLines=False
        sheet.freeze_panes=f'B{hdr+1}'
        sheet.print_title_rows=f'1:{hdr}'
        sheet.sheet_properties.pageSetUpPr.fitToPage=True
        sheet.page_setup.orientation='landscape'
        sheet.page_setup.paperSize=sheet.PAPERSIZE_A3 if sheet.max_column>12 else sheet.PAPERSIZE_A4
        sheet.page_setup.fitToWidth=max(1,(sheet.max_column+12)//13)
        sheet.page_setup.fitToHeight=0
        sheet.oddFooter.center.text='Page &P / &N'
        for i in range(1,sheet.max_column+1):
            samples=[str(sheet.cell(r,i).value or '') for r in range(hdr,min(sheet.max_row,50)+1)]
            width=min(58,max(12,max(map(len,samples),default=0)+2))
            sheet.column_dimensions[get_column_letter(i)].width=width
        for row in sheet.iter_rows(max_row=hdr):
            for cell in row:
                if cell.value is None:continue
                cell.fill=PatternFill('solid',fgColor='00468B')
                cell.font=Font(name='Arial',size=10,bold=True,color='FFFFFF')
                cell.alignment=Alignment(wrap_text=True,vertical='center')
        sheet.row_dimensions[hdr].height=max(35,sheet.row_dimensions[hdr].height or 0)
    w.save(dest)
    a,b=load_workbook(src,read_only=True),load_workbook(dest,read_only=True)
    assert a.sheetnames==b.sheetnames
    from itertools import zip_longest
    for x,y in zip(a,b):
        assert (x.max_row,x.max_column)==(y.max_row,y.max_column)
        for row,other in zip_longest(x.values,y.values):assert row==other,(src,x.title)
    a.close();b.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    args=parser.parse_args()
    assert args.dest.resolve()!=args.source.resolve()
    args.dest.mkdir(parents=True,exist_ok=True)
    for f in sorted(args.source.glob('*.xlsx')):
        format_table(f,args.dest/f.name)
        print(f.name,flush=True)


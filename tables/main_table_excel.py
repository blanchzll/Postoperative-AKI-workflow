"""Create an editable baseline table from the verified Table 1 display cells."""
import csv
import sys
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font,Alignment,Border,Side

dest=Path(sys.argv[1])/"main_table"
book=Workbook();sheet=book.active;sheet.title="Table 1"
with (dest/"Table_1.csv").open(encoding="utf-8-sig",newline="") as f:
    for row in csv.reader(f):sheet.append(row)
for c in sheet[1]:
    c.font=Font(bold=True)
    c.alignment=Alignment(wrap_text=True,vertical="center")
    c.border=Border(bottom=Side(style="thin",color="333333"))
sheet.row_dimensions[1].height=32
for col,w in zip("ABC",[45,29,26]):sheet.column_dimensions[col].width=w
sheet.freeze_panes="B2"
sheet.append(["Values are median (25th–75th percentile) or n (% of operations in the column)."])
sheet.merge_cells(start_row=sheet.max_row,start_column=1,end_row=sheet.max_row,end_column=3)
sheet.append(["The full cohort includes the paired subset. AKI, acute kidney injury."])
sheet.merge_cells(start_row=sheet.max_row,start_column=1,end_row=sheet.max_row,end_column=3)
sheet.sheet_properties.pageSetUpPr.fitToPage=True;sheet.page_setup.fitToWidth=1;sheet.page_setup.fitToHeight=1
book.save(dest/"Table_1.xlsx")


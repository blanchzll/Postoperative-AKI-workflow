"""Verify each displayed table against the frozen submission copy, including all workbook sheets."""
import json
import math
import os
import numbers
from pathlib import Path
import pandas as pd
from openpyxl import load_workbook
root=Path(__file__).resolve().parents[1]
out=Path(os.environ.get("AKI_REPLAY_OUTPUT",root/"outputs"))
report={}
for i in range(1,18):
    name=f"T{i:02}.csv"
    expected=pd.read_csv(root/"expected/tables"/name)
    actual=pd.read_csv(out/"tables"/name)
    pd.testing.assert_frame_equal(actual,expected,check_dtype=False,rtol=1e-10,atol=1e-12)
    report[name]={"rows":len(actual),"columns":len(actual.columns)}
for i in (18,19):
    name=f"T{i}.xlsx"
    src=load_workbook(root/"expected"/name,read_only=True,data_only=True)
    dst=load_workbook(out/"tables"/name,read_only=True,data_only=True)
    assert src.sheetnames==dst.sheetnames,(name,src.sheetnames,dst.sheetnames)
    report[name]={}
    for sheet in src.sheetnames:
        a=list(src[sheet].values)
        b=list(dst[sheet].values)
        assert len(a)==len(b),(name,sheet,len(a),len(b))
        for j,(row1,row2) in enumerate(zip(a,b),1):
            assert len(row1)==len(row2)
            for k,(x,y) in enumerate(zip(row1,row2),1):
                if isinstance(x,numbers.Real) and isinstance(y,numbers.Real):
                    eq=math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-12)
                else:
                    eq=(x==y)
                if not eq:raise ValueError((name,sheet,j,k,x,y))
        report[name][sheet]=len(a)
    src.close()
    dst.close()
(out/"table_verification.json").write_text(json.dumps(report,indent=2,ensure_ascii=False))
print(f"Verified {len(report)} tables.")

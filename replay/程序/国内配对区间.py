"""Replay matched-volume intervals from frozen scores. Needs numpy/pandas/scipy/sklearn/joblib."""
import argparse
import io
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/"原分析代码"/"主分析"))
from sensitivity import match

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores",type=Path)
    args=parser.parse_args()
    df=pd.read_csv(args.scores).query("cohort=='paired' and model=='ridge'").sort_values("excel_row")
    df=df.assign(sort_key=df.excel_row).reset_index(drop=True)
    assert len(df)==2428 and df.y.sum()==138
    replay=pd.DataFrame(match(df,df.p27.to_numpy(),df.p38.to_numpy(),family_size=4))
    with ZipFile(BASE/"资料"/"SUPPLEMENT_DATA.zip") as z:
        target=pd.read_csv(io.BytesIO(z.read("S07/FORENSIC_CHINA_EQUAL_INTERVALS.csv")))
    idx=["outcome","metric"]
    replay=replay.set_index(idx).sort_index()
    target=target.set_index(idx).sort_index()
    assert replay.index.equals(target.index)
    cols=["estimate","lower95","upper95","family_size","family_lower","family_upper"]
    np.testing.assert_allclose(replay[cols],target[cols],rtol=0,atol=1e-9)
    print("Matched-volume bootstrap: all",len(target),"outcome/metric rows verified.")

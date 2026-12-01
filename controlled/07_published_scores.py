"""Reconstruct the two published-score comparisons from restricted fixed predictions."""
import argparse
import math
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("predictions", type=Path, help="Approved directory containing the four score files")
args = parser.parse_args()
expected = pd.read_csv(root / "replay/既往临床评分/POINT_ESTIMATES.csv").set_index(["context", "model"])
for series in ("geography", "temporal"):
    for comparator, suffix, models in (
        ("SIM", "predictions", ("our_endop_cal", "SIM_original_2009")),
        ("Chen", "scores", ("our_full_preop_carryforward_cal", "Chen_Table4_ordinal_score")),
    ):
        frame = pd.read_csv(args.predictions / f"private_{comparator}_{series}_{suffix}.csv",
                            dtype={"excel_row":str,"group_hash":str},float_precision="round_trip")
        if frame.duplicated(["group_hash", "excel_row"]).any():
            raise ValueError("Duplicate operation identifier")
        for model in models:
            ordered = frame.sort_values([model, "group_hash", "excel_row"], ascending=[False,True,True])
            for quota in (10,20):
                selected = ordered.head(math.ceil(len(frame)*(quota/100)))
                target = expected.loc[(f"{comparator}_{series}",model)]
                assert len(selected) == target[f"capacity{quota}_reviewed_n"]
                assert selected.y.sum() == target[f"capacity{quota}_captured_n"]
                print(comparator,series,model,quota,len(selected),int(selected.y.sum()))

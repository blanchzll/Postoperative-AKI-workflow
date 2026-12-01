"""Read numeric reviewer inputs and calculate the common capacity summaries."""
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

INPUTS = Path(__file__).resolve().parents[1] / "inputs"


class Source:
    @staticmethod
    def get(name):
        if "/" in name:
            with ZipFile(INPUTS / "SUPPLEMENT_DATA.zip") as archive, archive.open(name) as stream:
                return pd.read_csv(stream)
        return pd.read_csv(INPUTS / name)


S = Source()


def lists(cohort, capacity=20):
    frame = S.get("centre_lists.csv")
    return frame[(frame.cohort == cohort) & (frame.capacity_pct == capacity)]


def summaries(cohort, capacity=20):
    fields = ["selected", "all_aki", "stage1", "stage23"]
    return lists(cohort, capacity).groupby("strategy")[fields].sum()


def budget_slots(k, n, cost):
    return (k * 100 - n * int(round(100 * cost))) // 100

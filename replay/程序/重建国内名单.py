"""Rebuild China main 20% lists from authorised frozen out-of-fold scores."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

def selected(rows, key, k):
    order = sorted(rows, key=lambda x: (-float(x[key]), x["group_hash"], int(x["excel_row"])))
    return {int(row["excel_row"]) for row in order[:k]}

def replay(path, cohort):
    centers = defaultdict(list)
    index = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row["cohort"] != cohort or row["model"] != "ridge":
                continue
            key = int(row["excel_row"])
            if key in index:
                raise ValueError("Duplicate operation within cohort")
            index[key] = row
            centers[row["center"]].append(row)
    if not centers:
        raise ValueError("Missing cohort or ridge scores")
    groups = defaultdict(set)
    for rows in centers.values():
        k = (len(rows) + 4) // 5
        pre = selected(rows, "p27", k)
        groups["9"].update(selected(rows, "p9", k))
        groups["27"].update(pre)
        if cohort == "paired":
            end = selected(rows, "p38", k)
            union = pre | end
            for name, members in {"38": end, "common": pre & end, "enter": end-pre,
                                  "leave": pre-end, "sequential": union,
                                  "pre_same_total": selected(rows, "p27", len(union))}.items():
                groups[name].update(members)
    def count(ids):
        return [len(ids), sum(int(index[i]["y"]) for i in ids),
                sum(int(index[i]["stage"]) >= 2 for i in ids)]
    return {name: count(ids) for name, ids in groups.items()}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    result = {name: replay(args.scores, name) for name in ("full", "paired")}
    expected = {"9":[487,58,15], "27":[487,60,14], "38":[487,68,14],
                "enter":[111,14,0], "leave":[111,6,0], "sequential":[598,74,14],
                "pre_same_total":[598,66,15]}
    for k, v in expected.items():
        if result["paired"][k] != v:
            raise ValueError((k, result["paired"][k], v))
    if [result["full"][k][:2] for k in ("9","27")] != [[743,100],[743,105]]:
        raise ValueError(result["full"])
    print(json.dumps(result, ensure_ascii=False, indent=2))

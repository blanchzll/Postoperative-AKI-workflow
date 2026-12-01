"""Build the BJA baseline characteristics table from the frozen cohort summaries."""
import csv, io, json, re, argparse
from pathlib import Path
from zipfile import ZipFile
ROOT=Path(__file__).resolve().parents[1]
COHORTS = ("China full", "China paired")
VARIABLES = [
    ("Age (yr)", "Age, years"),
    ("Sex, female", "Female, n (%)"),
    ("Sex, male", None),
    ("Preoperative creatinine (μmol litre⁻¹)", "Preoperative creatinine, μmol/L"),
    ("Blood urea nitrogen (mmol litre⁻¹)", "Blood urea nitrogen, mmol/L"),
    ("Haemoglobin (g litre⁻¹)", "Haemoglobin, g/L"),
    ("Albumin (g litre⁻¹)", "Albumin, g/L"),
    ("Diabetes", "Diabetes, n (%)"),
    ("Hypertension", "Hypertension, n (%)"),
    ("Heart disease", "Heart disease, n (%)"),
    ("Body mass index missing", "BMI missing, n (%)"),
    ("Any postoperative AKI", "Any AKI, n (%)"),
    ("Stage 2–3 AKI", "Stage 2 or 3, n (%)"),
]

def main_table(out, reference=None):
    with (out/"tables/T01.csv").open(encoding="utf-8-sig", newline="") as f:
        source = {r["Characteristic"]: r for r in csv.DictReader(f)}
    sizes = [int(source["Operations"][c]) for c in COHORTS]
    with ZipFile(ROOT/"inputs/SUPPLEMENT_DATA.zip") as z, z.open("S04/CASEMIX_PROFILE.csv") as f:
        sex = {r["cohort"]: r for r in csv.DictReader(io.TextIOWrapper(f)) if r["variable"]=="Sex"}
    male = []
    for cohort, n in zip(("all","paired"), sizes):
        levels = json.loads(sex[cohort]["levels"])
        if int(sex[cohort]["missing"]) or sum(levels.values()) != n:
            raise ValueError(f"Sex denominator mismatch: {cohort}")
        count = levels["1"]
        male.append(f"{count:,} ({100*count/n:.1f})")
    header = ["Characteristic", f"Full preoperative cohort\n(n={sizes[0]:,})", f"Paired subset\n(n={sizes[1]:,})"]
    rows = [header]
    for label, key in VARIABLES:
        values = male if key is None else [source[key][c].replace("·",".").replace("%","") for c in COHORTS]
        values = [re.sub(r"^\d{4}(?= )", lambda m: f"{int(m[0]):,}", v) for v in values]
        rows.append([label, *values])
    if reference is not None:
        with reference.open(encoding="utf-8-sig",newline="") as f:
            if rows != list(csv.reader(f)):
                raise ValueError("Table 1 differs from the cells in the approved BJA Word manuscript")
    dest = out/"main_table"
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/"Table_1.csv").open("w",encoding="utf-8-sig",newline="") as f:
        csv.writer(f).writerows(rows)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path)
    args=parser.parse_args()
    main_table(args.out, args.reference)

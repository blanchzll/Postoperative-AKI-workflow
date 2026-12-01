"""Refit the China main ridge models using the original, hash-locked feature release."""
import argparse
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "原分析代码" / "主分析"))
import iecv

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Directory containing original MANIFEST.json and inputs/")
    parser.add_argument("output", type=Path, help="New private CSV for individual predictions")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output filename")
    iecv.LOCK = args.release
    data, spec = iecv.load()
    fits = []
    for name, frame in data.items():
        fields = {width: parts for width, parts in spec.items() if name == "paired" or width < 38}
        for hospital in sorted(frame.center.unique()):
            prediction, _ = iecv.fold_fit(name, frame, fields, "ridge", hospital)
            fits.append(prediction)
    combined = pd.concat(fits, ignore_index=True)
    if len(combined) != 3710+2428:
        raise ValueError("Unexpected number of predictions")
    import os
    with os.fdopen(os.open(args.output, os.O_CREAT|os.O_EXCL|os.O_WRONLY, 0o600), "w") as stream:
        combined.to_csv(stream, index=False)

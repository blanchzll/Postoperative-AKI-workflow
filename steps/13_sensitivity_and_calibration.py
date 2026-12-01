"""Export the frozen stratified, endpoint, performance, calibration and decision-curve results."""
from pathlib import Path
from zipfile import ZipFile
import os
root=Path(__file__).resolve().parents[1]
out=Path(os.getenv('AKI_REPLAY_OUTPUT',root/'outputs'))/'sensitivity'
with ZipFile(root/'inputs/SUPPLEMENT_DATA.zip') as z:
    for name in z.namelist():
        if name.split('/')[0] in {'S01','S02','S03','S04','S05','S06','S09','S10','S11','S12','S13','S15'} and name.endswith('.csv'):
            f=out/name
            f.parent.mkdir(exist_ok=True,parents=True)
            f.write_bytes(z.read(name))
print('Exported locked estimates and bootstrap intervals by endpoint, centre and policy.')

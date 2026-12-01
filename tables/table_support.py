from pathlib import Path
import os, sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
from numerical_inputs import S, summaries, lists, budget_slots
out=Path(os.getenv('AKI_REPLAY_OUTPUT',root/'outputs'))/'tables'
out.mkdir(parents=True,exist_ok=True)
def add(name,title,frame,source):
    frame.to_csv(out/(name+'.csv'),index=False)
    print(f'{name}: {len(frame)} rows / {source}')

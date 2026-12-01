"""Illustrative data costs and feasible review places."""
from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parents[1]
for table in [7, 8]:
    subprocess.run([sys.executable,str(root/"tables"/f"T{table:02d}.py")],check=True)

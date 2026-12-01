"""Case coverage at matched final capacity."""
from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parents[1]
for table in [5, 6]:
    subprocess.run([sys.executable,str(root/"tables"/f"T{table:02d}.py")],check=True)

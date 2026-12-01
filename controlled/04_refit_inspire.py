"""Delegate to the frozen analysis implementation; run with --help for arguments."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parents[1]/"replay/程序/复现INSPIRE本地比较.py"),run_name="__main__")

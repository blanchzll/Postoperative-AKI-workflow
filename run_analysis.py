"""Replay the BJA numerical analyses and verify the resulting tables."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def link_input(name, target, scratch):
    if not target.is_dir():
        raise FileNotFoundError(f"Required input directory: {target}")
    (scratch / name).symlink_to(target, target_is_directory=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="Extracted AKI_reviewer_code input directory")
    parser.add_argument("--out", required=True, type=Path, help="New or empty output directory")
    parser.add_argument("--bja", type=Path, help="Optional BJA reproduction directory with expected/ and frozen_tables/")
    parser.add_argument("--controlled", choices=[f"{i:02}" for i in range(1, 8)], help="Run one restricted-data entry point")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="Arguments for the controlled entry point, after --")
    args = parser.parse_args()
    if args.arguments and not args.controlled:
        parser.error("Additional arguments require --controlled")
    inputs = args.inputs.resolve()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"Output directory must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "AKI_REPLAY_OUTPUT": str(out), "PYTHONDONTWRITEBYTECODE": "1"}
    def execute(script, *options):
        subprocess.run([sys.executable, str(script), *map(str, options)], check=True, env=env)

    with TemporaryDirectory(prefix=".replay-", dir=out) as work:
        scratch = Path(work)
        for directory in ("steps", "tables", "replay", "controlled"):
            shutil.copytree(ROOT / directory, scratch / directory)
        for name in ("aggregate", "expected"):
            link_input(name, inputs / name, scratch)
        link_input("inputs", inputs / "plots/data", scratch)
        for name in ("既往临床评分", "资料", "规则"):
            link_input("replay/" + name, inputs / "replay" / name, scratch)

        if args.controlled:
            script, = (scratch / "controlled").glob(args.controlled + "_*.py")
            options = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
            execute(script, *options)
            return

        for script in sorted((scratch / "steps").glob("*.py")):
            execute(script)
        options = []
        if args.bja:
            bja = args.bja.resolve()
            link_input("frozen_tables", bja / "frozen_tables", scratch)
            options = ["--reference", bja / "expected/BJA_Table_1.csv"]
        execute(scratch / "tables/main_table.py", out, *options)
        execute(scratch / "tables/main_table_excel.py", out)
        if args.bja:
            execute(scratch / "tables/publication_tables.py")
    print(f"Verified numerical replay: {out}")


if __name__ == "__main__":
    main()

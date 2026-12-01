"""Read-only byte-integrity replay of this server-bound analysis delivery."""
from pathlib import Path
import json
import hashlib

ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    index = json.loads((ROOT / "REPRODUCIBILITY_INDEX.json").read_text())
    checked = 0
    for path, expected in index["files"].items():
        assert file_sha256(ROOT / path) == expected, path
        checked += 1
    for path, expected in index["external_frozen_dependencies"].items():
        assert file_sha256(path) == expected, path
        checked += 1
    print(json.dumps({"status": "PASS_READ_ONLY_DELIVERY_FILE_INTEGRITY", "files_checked": checked, "owned_artifacts": len(index["files"]), "external_frozen_dependencies": len(index["external_frozen_dependencies"]), "model_training_or_result_writes": 0}))


if __name__ == "__main__":
    main()

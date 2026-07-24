from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "release_manifest.json"
MANIFEST_RELATIVE = MANIFEST.relative_to(ROOT).as_posix()


def run_git(*args: str) -> bytes:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return result.stdout


def staged_paths() -> list[str]:
    raw = run_git("ls-files", "-z")
    return sorted(
        item.decode("utf-8")
        for item in raw.split(b"\0")
        if item and item.decode("utf-8") != MANIFEST_RELATIVE
    )


def staged_blob(relative: str) -> bytes:
    return run_git("show", f":{relative}")


def main() -> int:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if payload.get("status") != "spva_ag_public_release_candidate_valid":
        raise RuntimeError("release manifest status drifted")
    declared = {item["path"]: item for item in payload["files"]}
    actual = staged_paths()
    if set(declared) != set(actual):
        raise RuntimeError("release manifest file inventory drifted")
    for relative in actual:
        item = declared[relative]
        content = staged_blob(relative)
        if len(content) != item["bytes"]:
            raise RuntimeError(f"release manifest byte count drifted: {relative}")
        if hashlib.sha256(content).hexdigest() != item["sha256"]:
            raise RuntimeError(f"release manifest hash drifted: {relative}")
    print(f"Release manifest verified: {len(actual)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

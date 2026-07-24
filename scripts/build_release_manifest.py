from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "release_manifest.json"
OUTPUT_RELATIVE = OUTPUT.relative_to(ROOT).as_posix()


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
        if item and item.decode("utf-8") != OUTPUT_RELATIVE
    )


def staged_blob(relative: str) -> bytes:
    return run_git("show", f":{relative}")


def main() -> int:
    if OUTPUT.exists():
        raise RuntimeError(f"no-overwrite manifest already exists: {OUTPUT}")
    files = []
    for relative in staged_paths():
        content = staged_blob(relative)
        files.append(
            {
                "path": relative,
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )
    payload = {
        "schema_version": 1,
        "status": "spva_ag_public_release_candidate_valid",
        "version": "0.1.0",
        "files": files,
        "declarations": {
            "private_observations_included": False,
            "row_level_evaluation_evidence_included": False,
            "model_artifacts_included": False,
            "global_netcdf_included": False,
            "production_hmac_key_included": False,
        },
    }
    OUTPUT.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUTPUT} with {len(files)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

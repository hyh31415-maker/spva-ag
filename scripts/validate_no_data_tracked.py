from __future__ import annotations

import subprocess
import sys
from pathlib import PurePosixPath

FORBIDDEN_SUFFIXES = {
    ".parquet",
    ".xlsx",
    ".nc",
    ".h5",
    ".hdf5",
    ".zarr",
    ".pkl",
    ".pickle",
    ".joblib",
    ".npy",
    ".npz",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
}

LOCAL_ONLY_ROOTS = {"data", "outputs", "models"}

ALLOWED_CSV_PREFIXES = {
    "data_registry",
    "release_evidence",
}


def _git_paths(*args: str) -> set[str]:
    result = subprocess.run(
        ["git", *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return {line.strip().replace("\\", "/") for line in result.stdout.splitlines() if line.strip()}


def _csv_allowed(path: str) -> bool:
    if not path.endswith(".csv"):
        return True
    if path.endswith(".schema.csv"):
        return True
    return any(
        path == prefix or path.startswith(f"{prefix}/")
        for prefix in ALLOWED_CSV_PREFIXES
    )


def _is_forbidden(path: str) -> bool:
    posix_path = PurePosixPath(path)
    if posix_path.parts and posix_path.parts[0] in LOCAL_ONLY_ROOTS:
        return True
    suffix = posix_path.suffix.lower()
    if suffix == ".csv":
        return not _csv_allowed(path)
    return suffix in FORBIDDEN_SUFFIXES


def main() -> int:
    paths = set()
    paths.update(_git_paths("ls-files"))
    paths.update(_git_paths("diff", "--cached", "--name-only", "--diff-filter=ACMR"))

    offenders = sorted(path for path in paths if _is_forbidden(path))
    if offenders:
        print("Forbidden tracked data or artifact paths detected:")
        for path in offenders:
            print(f"- {path}")
        return 1

    print("No forbidden tracked data or artifacts detected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

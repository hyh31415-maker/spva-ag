from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PRIVATE_PATH_PATTERNS = {
    "windows_absolute_path": re.compile(r"\b[A-Za-z]:[\\/]"),
    "macos_user_path": re.compile(r"/Users/[^\s`'\"\])>]+"),
    "linux_home_path": re.compile(r"/home/[^\s`'\"\])>]+"),
}

SECRET_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|secret|password)\b\s*[:=]\s*"
    r"[\"']?[A-Za-z0-9_\-./+=]{16,}"
)

TEXT_SUFFIXES = {
    ".cfg",
    ".cff",
    ".csv",
    ".gitignore",
    ".ini",
    ".json",
    ".md",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}


def _git_paths(*args: str) -> set[str]:
    result = subprocess.run(
        ["git", *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


def _is_text_candidate(path: Path) -> bool:
    return path.name in {".gitignore", ".gitattributes"} or path.suffix.lower() in TEXT_SUFFIXES


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (FileNotFoundError, UnicodeDecodeError):
        return None


def _is_self_pattern_definition(git_path: str, label: str, line: str) -> bool:
    return (
        git_path == "scripts/validate_text_hygiene.py"
        and label in line
        and "re.compile" in line
    )


def main() -> int:
    offenders: list[str] = []

    paths = set()
    paths.update(_git_paths("ls-files"))
    paths.update(_git_paths("diff", "--cached", "--name-only", "--diff-filter=ACMR"))

    for git_path in sorted(paths):
        path = Path(git_path)
        if not _is_text_candidate(path):
            continue

        text = _read_text(path)
        if text is None:
            continue

        for label, pattern in PRIVATE_PATH_PATTERNS.items():
            for match in pattern.finditer(text):
                line_no = text.count("\n", 0, match.start()) + 1
                line = text.splitlines()[line_no - 1]
                if _is_self_pattern_definition(git_path, label, line):
                    continue
                offenders.append(f"{git_path}:{line_no}: {label}: {match.group(0)}")

        for match in SECRET_ASSIGNMENT_PATTERN.finditer(text):
            line_no = text.count("\n", 0, match.start()) + 1
            offenders.append(f"{git_path}:{line_no}: possible_secret_assignment")

    if offenders:
        print("Tracked text hygiene issues detected:")
        for offender in offenders:
            print(f"- {offender}")
        return 1

    print("No private paths or obvious secret assignments detected in tracked text.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Resolved containment and link-safe local E11 run mutations."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Literal


RunKind = Literal["outputs", "models"]
_E11_PARENTS: dict[RunKind, Path] = {
    "outputs": Path("outputs/supplementary_experiments/E11_domain_spectral_baselines"),
    "models": Path("models/supplementary_experiments/E11_domain_spectral_baselines"),
}
_E11_RUN_VERSION = "v2"
_REGISTERED_RUNS: dict[str, tuple[str, dict[RunKind, Path]]] = {
    "E11_domain_spectral_baselines": (_E11_RUN_VERSION, _E11_PARENTS),
    "E12_surface_protection_depth": (
        "v1",
        {
            "outputs": Path(
                "outputs/supplementary_experiments/E12_surface_protection_depth"
            ),
            "models": Path(
                "models/supplementary_experiments/E12_surface_protection_depth"
            ),
        },
    ),
    "E13_climatology_matched_validation": (
        "v1",
        {
            "outputs": Path(
                "outputs/supplementary_experiments/E13_climatology_matched_validation"
            ),
            "models": Path(
                "models/supplementary_experiments/E13_climatology_matched_validation"
            ),
        },
    ),
}


class LocalRunSafetyError(ValueError):
    """Raised when a local path cannot be proven safe for an E11 operation."""


def _lexists(path: Path) -> bool:
    return os.path.lexists(path)


def _is_link_or_reparse(path: Path) -> bool:
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None and isjunction(path):
        return True
    try:
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
    except OSError:
        return False
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def resolve_project_root(project_root: str | Path) -> Path:
    try:
        root = Path(project_root).resolve(strict=True)
    except OSError as exc:
        raise LocalRunSafetyError("E11 project root must exist") from exc
    if not root.is_dir():
        raise LocalRunSafetyError("E11 project root must be a directory")
    return root


def _logical_path(root: Path, candidate: str | Path, *, label: str) -> Path:
    path = Path(candidate)
    if not path.is_absolute():
        path = root / path
    logical = Path(os.path.abspath(path))
    try:
        logical.relative_to(root)
    except ValueError as exc:
        raise LocalRunSafetyError(
            f"{label} must remain inside the resolved project root"
        ) from exc
    return logical


def resolve_existing_contained(
    project_root: str | Path,
    candidate: str | Path,
    *,
    label: str,
    require_file: bool | None = None,
) -> Path:
    root = resolve_project_root(project_root)
    logical = _logical_path(root, candidate, label=label)
    try:
        resolved = logical.resolve(strict=True)
    except OSError as exc:
        raise LocalRunSafetyError(
            f"Required {label} does not resolve with strict=True"
        ) from exc
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise LocalRunSafetyError(
            f"Required {label} resolves outside the project root"
        ) from exc
    if require_file is True and not resolved.is_file():
        raise LocalRunSafetyError(f"Required {label} must be a file")
    if require_file is False and not resolved.is_dir():
        raise LocalRunSafetyError(f"Required {label} must be a directory")
    return resolved


def resolve_readonly_data_input(
    project_root: str | Path,
    candidate: str | Path,
    *,
    label: str,
    require_file: bool | None = None,
) -> Path:
    """Validate an existing read-only authority path under logical ``data/``.

    The worktree may intentionally expose its top-level ``data`` directory as a
    junction or symlink to shared read-only data. This helper accepts only that
    exact top-level link, rejects any nested link/reparse component below it,
    verifies the resolved candidate remains below the resolved data target, and
    returns the logical project path so reports keep ``data/...`` display paths.
    """

    root = resolve_project_root(project_root)
    logical = _logical_path(root, candidate, label=label)
    data_root = root / "data"
    try:
        relative_to_data = logical.relative_to(data_root)
    except ValueError as exc:
        raise LocalRunSafetyError(
            f"Required {label} must be logically below the project data root"
        ) from exc
    try:
        resolved_data_root = data_root.resolve(strict=True)
    except OSError as exc:
        raise LocalRunSafetyError(
            "Required project data root does not resolve with strict=True"
        ) from exc
    if not resolved_data_root.is_dir():
        raise LocalRunSafetyError("Required project data root must be a directory")

    current = data_root
    for part in relative_to_data.parts:
        current = current / part
        if _lexists(current) and _is_link_or_reparse(current):
            raise LocalRunSafetyError(
                f"Required {label} contains a nested link or reparse point below data/"
            )

    try:
        resolved = logical.resolve(strict=True)
    except OSError as exc:
        raise LocalRunSafetyError(
            f"Required {label} does not resolve with strict=True"
        ) from exc
    try:
        resolved.relative_to(resolved_data_root)
    except ValueError as exc:
        raise LocalRunSafetyError(
            f"Required {label} resolves outside the resolved data root"
        ) from exc
    if require_file is True and not resolved.is_file():
        raise LocalRunSafetyError(f"Required {label} must be a file")
    if require_file is False and not resolved.is_dir():
        raise LocalRunSafetyError(f"Required {label} must be a directory")
    return logical


def _parent_relative(kind: RunKind) -> Path:
    try:
        return _E11_PARENTS[kind]
    except KeyError as exc:
        raise LocalRunSafetyError(f"Unsupported E11 local-run kind: {kind}") from exc


def _registered_parent_relative(
    kind: RunKind,
    experiment_id: str,
    version: str,
) -> Path:
    try:
        registered_version, parents = _REGISTERED_RUNS[str(experiment_id)]
        parent = parents[kind]
    except KeyError as exc:
        raise LocalRunSafetyError("Unsupported registered local-run namespace") from exc
    if str(version) != registered_version:
        raise LocalRunSafetyError(
            f"Registered {experiment_id} run version must be {registered_version}"
        )
    return parent


def _ensure_plain_directory_chain(
    root: Path, relative: Path, *, create: bool = True
) -> Path:
    current = root
    for part in relative.parts:
        current = current / part
        if _lexists(current):
            if _is_link_or_reparse(current):
                raise LocalRunSafetyError(
                    "E11 permitted parent contains a link or reparse point"
                )
            if not current.is_dir():
                raise LocalRunSafetyError(
                    "E11 permitted parent contains a non-directory component"
                )
        else:
            if not create:
                raise LocalRunSafetyError(
                    "Required E11 permitted parent does not exist"
                )
            current.mkdir()
        resolved = current.resolve(strict=True)
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise LocalRunSafetyError(
                "E11 permitted parent resolves outside the project root"
            ) from exc
    return current.resolve(strict=True)


def _permitted_parent(root: Path, kind: RunKind, *, create: bool) -> Path:
    relative = _parent_relative(kind)
    if create:
        return _ensure_plain_directory_chain(root, relative)
    return _ensure_plain_directory_chain(root, relative, create=False)


def _registered_permitted_parent(
    root: Path,
    kind: RunKind,
    experiment_id: str,
    version: str,
    *,
    create: bool,
) -> Path:
    relative = _registered_parent_relative(kind, experiment_id, version)
    return _ensure_plain_directory_chain(root, relative, create=create)


def _assert_existing_components_plain(parent: Path, candidate: Path) -> None:
    current = parent
    for part in candidate.relative_to(parent).parts:
        current = current / part
        if _lexists(current) and _is_link_or_reparse(current):
            raise LocalRunSafetyError("E11 path contains a link or reparse point")


def _validate_e11_candidate(
    root: Path, candidate: str | Path, kind: RunKind
) -> tuple[Path, Path]:
    logical = _logical_path(root, candidate, label=f"E11 {kind} path")
    parent = _permitted_parent(root, kind, create=False)
    try:
        relative = logical.relative_to(parent)
    except ValueError as exc:
        raise LocalRunSafetyError(
            f"E11 {kind} path is outside the exact permitted E11 parent"
        ) from exc
    if not relative.parts:
        raise LocalRunSafetyError("Refusing to mutate the E11 permitted parent itself")
    first = relative.parts[0]
    if first != _E11_RUN_VERSION and not first.startswith(
        f"{_E11_RUN_VERSION}.staging-"
    ):
        raise LocalRunSafetyError("E11 path is outside the frozen v2 run namespace")
    _assert_existing_components_plain(parent, logical)
    return logical, parent


def _validate_registered_candidate(
    root: Path,
    candidate: str | Path,
    kind: RunKind,
    experiment_id: str,
    version: str,
) -> tuple[Path, Path]:
    logical = _logical_path(root, candidate, label=f"{experiment_id} {kind} path")
    parent = _registered_permitted_parent(
        root,
        kind,
        experiment_id,
        version,
        create=False,
    )
    try:
        relative = logical.relative_to(parent)
    except ValueError as exc:
        raise LocalRunSafetyError(
            f"{experiment_id} {kind} path is outside its registered parent"
        ) from exc
    if not relative.parts:
        raise LocalRunSafetyError("Refusing to mutate a registered experiment parent")
    first = relative.parts[0]
    if first != version and not first.startswith(f"{version}.staging-"):
        raise LocalRunSafetyError(
            f"{experiment_id} path is outside the registered {version} namespace"
        )
    _assert_existing_components_plain(parent, logical)
    return logical, parent


def _is_ignored_mutable_path(root: Path, path: Path) -> bool:
    relative = path.relative_to(root).as_posix()
    try:
        completed = subprocess.run(
            ["git", "check-ignore", "--quiet", "--", relative],
            cwd=root,
            check=False,
            capture_output=True,
        )
    except OSError:
        completed = None
    if completed is not None and completed.returncode == 0:
        return True
    ignore_path = root / ".gitignore"
    if not ignore_path.is_file():
        return False
    top_level = relative.split("/", 1)[0]
    patterns = {
        line.strip()
        for line in ignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    return f"/{top_level}/" in patterns or f"{top_level}/" in patterns


def prepare_registered_run_root(
    project_root: str | Path,
    candidate: str | Path,
    *,
    kind: RunKind,
    experiment_id: str,
    version: str,
    allow_existing: bool,
    require_ignored: bool = True,
) -> Path:
    root = resolve_project_root(project_root)
    parent = _registered_permitted_parent(
        root,
        kind,
        experiment_id,
        version,
        create=True,
    )
    expected = parent / version
    logical = _logical_path(root, candidate, label=f"{experiment_id} {kind} root")
    if logical != expected:
        raise LocalRunSafetyError(
            f"{experiment_id} {kind} root must be the exact registered {version} path"
        )
    if require_ignored and not _is_ignored_mutable_path(root, logical):
        raise LocalRunSafetyError(
            f"Registered {experiment_id} {kind} root must be ignored by git"
        )
    if _lexists(logical):
        if _is_link_or_reparse(logical):
            raise LocalRunSafetyError(
                f"{experiment_id} {kind} root is a link or reparse point"
            )
        resolved = resolve_existing_contained(
            root,
            logical,
            label=f"{experiment_id} {kind} root",
            require_file=False,
        )
        if not allow_existing:
            raise FileExistsError(f"Fresh {experiment_id} {kind} root already exists")
        return resolved
    return logical


def prepare_e11_run_root(
    project_root: str | Path,
    candidate: str | Path,
    *,
    kind: RunKind,
    allow_existing: bool,
) -> Path:
    try:
        return prepare_registered_run_root(
            project_root,
            candidate,
            kind=kind,
            experiment_id="E11_domain_spectral_baselines",
            version=_E11_RUN_VERSION,
            allow_existing=allow_existing,
            require_ignored=False,
        )
    except FileExistsError as exc:
        label = "outputs" if kind == "outputs" else "models"
        raise FileExistsError(f"Fresh E11 {label} root already exists") from exc


def _assert_plain_tree(path: Path) -> None:
    if _is_link_or_reparse(path):
        raise LocalRunSafetyError("E11 cleanup target contains a link or reparse point")
    if not path.is_dir():
        return
    with os.scandir(path) as entries:
        for entry in entries:
            child = Path(entry.path)
            if entry.is_symlink() or _is_link_or_reparse(child):
                raise LocalRunSafetyError(
                    "E11 cleanup target contains a link or reparse point"
                )
            if entry.is_dir(follow_symlinks=False):
                _assert_plain_tree(child)


def safe_remove_e11_path(
    project_root: str | Path,
    candidate: str | Path,
    *,
    kind: RunKind,
) -> None:
    root = resolve_project_root(project_root)
    logical, parent = _validate_e11_candidate(root, candidate, kind)
    if not _lexists(logical):
        return
    if _is_link_or_reparse(logical):
        raise LocalRunSafetyError("E11 cleanup target is a link or reparse point")
    resolved = resolve_existing_contained(
        root, logical, label=f"E11 {kind} cleanup target"
    )
    try:
        resolved.relative_to(parent)
    except ValueError as exc:
        raise LocalRunSafetyError(
            "E11 cleanup target resolves outside its permitted parent"
        ) from exc
    _assert_plain_tree(logical)
    if logical.is_dir():
        shutil.rmtree(logical)
    else:
        logical.unlink()


def safe_remove_registered_path(
    project_root: str | Path,
    candidate: str | Path,
    *,
    kind: RunKind,
    experiment_id: str,
    version: str,
) -> None:
    root = resolve_project_root(project_root)
    logical, parent = _validate_registered_candidate(
        root, candidate, kind, experiment_id, version
    )
    if not _lexists(logical):
        return
    if _is_link_or_reparse(logical):
        raise LocalRunSafetyError("Cleanup target is a link or reparse point")
    resolved = resolve_existing_contained(
        root, logical, label=f"{experiment_id} {kind} cleanup target"
    )
    try:
        resolved.relative_to(parent)
    except ValueError as exc:
        raise LocalRunSafetyError(
            "Cleanup target resolves outside its registered parent"
        ) from exc
    _assert_plain_tree(logical)
    if logical.is_dir():
        shutil.rmtree(logical)
    else:
        logical.unlink()


def validate_registered_plain_tree(
    project_root: str | Path,
    candidate: str | Path,
    *,
    kind: RunKind,
    experiment_id: str,
    version: str,
) -> Path:
    root = resolve_project_root(project_root)
    logical, parent = _validate_registered_candidate(
        root, candidate, kind, experiment_id, version
    )
    resolved = resolve_existing_contained(
        root,
        logical,
        label=f"{experiment_id} {kind} artifact tree",
        require_file=False,
    )
    try:
        resolved.relative_to(parent)
    except ValueError as exc:
        raise LocalRunSafetyError(
            "Artifact tree resolves outside its registered parent"
        ) from exc
    _assert_plain_tree(logical)
    return resolved


def prepare_registered_staging_directory(
    project_root: str | Path,
    final_path: str | Path,
    *,
    kind: RunKind,
    experiment_id: str,
    version: str,
) -> Path:
    root = resolve_project_root(project_root)
    _registered_permitted_parent(
        root,
        kind,
        experiment_id,
        version,
        create=True,
    )
    logical, _ = _validate_registered_candidate(
        root, final_path, kind, experiment_id, version
    )
    if _lexists(logical):
        raise ValueError("Final registered run directory already exists")
    parent = _ensure_plain_directory_chain(root, logical.parent.relative_to(root))
    return Path(
        tempfile.mkdtemp(
            prefix=f"{version}.staging-",
            dir=parent,
        )
    )


def cleanup_registered_staging_siblings(
    project_root: str | Path,
    *,
    kind: RunKind,
    experiment_id: str,
    version: str,
) -> None:
    root = resolve_project_root(project_root)
    parent = _registered_permitted_parent(
        root,
        kind,
        experiment_id,
        version,
        create=True,
    )
    for candidate in parent.glob(f"{version}.staging-*"):
        safe_remove_registered_path(
            root,
            candidate,
            kind=kind,
            experiment_id=experiment_id,
            version=version,
        )


def safe_promote_registered_directory(
    project_root: str | Path,
    staged: str | Path,
    final: str | Path,
    *,
    kind: RunKind,
    experiment_id: str,
    version: str,
) -> None:
    root = resolve_project_root(project_root)
    staged_logical, _ = _validate_registered_candidate(
        root, staged, kind, experiment_id, version
    )
    final_logical, _ = _validate_registered_candidate(
        root, final, kind, experiment_id, version
    )
    resolve_existing_contained(
        root,
        staged_logical,
        label=f"{experiment_id} staged {kind} directory",
        require_file=False,
    )
    _assert_plain_tree(staged_logical)
    if _lexists(final_logical):
        raise ValueError("Final registered run directory appeared before promotion")
    os.replace(staged_logical, final_logical)


def safe_promote_registered_roots(
    project_root: str | Path,
    *,
    staged_output: str | Path,
    final_output: str | Path,
    staged_model: str | Path,
    final_model: str | Path,
    experiment_id: str,
    version: str,
    require_ignored: bool = True,
) -> None:
    root = resolve_project_root(project_root)
    if require_ignored:
        for candidate in (Path(final_output), Path(final_model)):
            logical = _logical_path(root, candidate, label="registered final root")
            if not _is_ignored_mutable_path(root, logical):
                raise LocalRunSafetyError("Registered mutable roots must be ignored by git")
    promoted_model = False
    try:
        safe_promote_registered_directory(
            root,
            staged_model,
            final_model,
            kind="models",
            experiment_id=experiment_id,
            version=version,
        )
        promoted_model = True
        safe_promote_registered_directory(
            root,
            staged_output,
            final_output,
            kind="outputs",
            experiment_id=experiment_id,
            version=version,
        )
    except Exception:
        if promoted_model:
            safe_remove_registered_path(
                root,
                final_model,
                kind="models",
                experiment_id=experiment_id,
                version=version,
            )
        raise


def validate_e11_plain_tree(
    project_root: str | Path,
    candidate: str | Path,
    *,
    kind: RunKind,
) -> Path:
    root = resolve_project_root(project_root)
    logical, parent = _validate_e11_candidate(root, candidate, kind)
    resolved = resolve_existing_contained(
        root,
        logical,
        label=f"E11 {kind} artifact tree",
        require_file=False,
    )
    try:
        resolved.relative_to(parent)
    except ValueError as exc:
        raise LocalRunSafetyError(
            "E11 artifact tree resolves outside its permitted parent"
        ) from exc
    _assert_plain_tree(logical)
    return resolved


def cleanup_e11_staging_siblings(
    project_root: str | Path,
    final_root: str | Path,
    *,
    kind: RunKind,
) -> None:
    root = resolve_project_root(project_root)
    logical, _ = _validate_e11_candidate(root, final_root, kind)
    for candidate in logical.parent.glob(f"{logical.name}.staging-*"):
        safe_remove_e11_path(root, candidate, kind=kind)


def prepare_e11_staging_directory(
    project_root: str | Path,
    final_path: str | Path,
    *,
    kind: RunKind,
) -> Path:
    root = resolve_project_root(project_root)
    logical, _ = _validate_e11_candidate(root, final_path, kind)
    if _lexists(logical):
        raise ValueError("E11 final run directory already exists")
    parent = _ensure_plain_directory_chain(root, logical.parent.relative_to(root))
    return Path(tempfile.mkdtemp(prefix=".e11-staging-", dir=parent))


def safe_promote_e11_directory(
    project_root: str | Path,
    staged: str | Path,
    final: str | Path,
    *,
    kind: RunKind,
) -> None:
    root = resolve_project_root(project_root)
    staged_logical, _ = _validate_e11_candidate(root, staged, kind)
    final_logical, _ = _validate_e11_candidate(root, final, kind)
    resolve_existing_contained(
        root,
        staged_logical,
        label=f"E11 staged {kind} directory",
        require_file=False,
    )
    _assert_plain_tree(staged_logical)
    if _lexists(final_logical):
        raise ValueError("E11 final run directory appeared before promotion")
    os.replace(staged_logical, final_logical)


__all__ = [
    "LocalRunSafetyError",
    "cleanup_e11_staging_siblings",
    "cleanup_registered_staging_siblings",
    "prepare_e11_run_root",
    "prepare_e11_staging_directory",
    "prepare_registered_run_root",
    "prepare_registered_staging_directory",
    "resolve_existing_contained",
    "resolve_project_root",
    "resolve_readonly_data_input",
    "safe_promote_e11_directory",
    "safe_promote_registered_directory",
    "safe_promote_registered_roots",
    "safe_remove_e11_path",
    "safe_remove_registered_path",
    "validate_e11_plain_tree",
    "validate_registered_plain_tree",
]

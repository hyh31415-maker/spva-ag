"""Shared fail-closed primitives for v2 multi-source sample audit batches.

The batch engine deliberately does not understand any scientific file format.  It
owns the target-read gate, cache/publication contracts, and bounded scheduling so
source adapters can remain small and deterministic.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, TypeVar

from spva_ag.audit.v2_sample_audit_core import json_sha, sha256_path


BATCH_ENGINE_SCHEMA_VERSION = 2
_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_FORBIDDEN_TARGET_FIELDS = frozenset(
    {
        "target",
        "target_value",
        "raw_target",
        "raw_target_value",
        "ag",
        "absorption_value",
    }
)
_T = TypeVar("_T")
_R = TypeVar("_R")


class SampleBatchEngineError(RuntimeError):
    """Raised when a shared v2 batch safety contract fails."""


@dataclass(frozen=True)
class VerifiedSource:
    """An authority-bound source opened once for hashing and parsing."""

    stream: BinaryIO
    path: Path
    relative_path: str
    size: int
    sha256: str


def _is_link_or_reparse(path: Path, details: os.stat_result | None = None) -> bool:
    details = details or path.lstat()
    return path.is_symlink() or bool(
        getattr(details, "st_file_attributes", 0) & _REPARSE_POINT
    )


def _identity(details: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        details.st_dev,
        details.st_ino,
        details.st_size,
        details.st_mtime_ns,
        details.st_nlink,
    )


def _validate_root(root: Path, *, label: str) -> Path:
    details = root.lstat()
    if not stat.S_ISDIR(details.st_mode) or _is_link_or_reparse(root, details):
        raise SampleBatchEngineError(f"{label} is a link or non-directory")
    return root.resolve(strict=True)


def _validate_contained_path(root: Path, relative_path: str) -> Path:
    if not relative_path or Path(relative_path).is_absolute():
        raise SampleBatchEngineError("registered relative path is unsafe")
    lexical = Path(relative_path)
    if any(part in {"", ".", ".."} for part in lexical.parts):
        raise SampleBatchEngineError("registered relative path contains traversal")
    resolved_root = _validate_root(root, label="source root")
    current = root
    for part in lexical.parts:
        current = current / part
        details = current.lstat()
        if _is_link_or_reparse(current, details):
            raise SampleBatchEngineError("registered source path contains a link")
    candidate = current.resolve(strict=True)
    if not candidate.is_relative_to(resolved_root):
        raise SampleBatchEngineError("registered source path escaped its root")
    details = candidate.lstat()
    if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
        raise SampleBatchEngineError("registered source is not single-link regular file")
    return candidate


@contextmanager
def open_verified_source(
    *,
    source_root: Path,
    relative_path: str,
    expected_bytes: int,
    expected_sha256: str,
    chunk_bytes: int = 1024 * 1024,
) -> Iterator[VerifiedSource]:
    """Revalidate a registered path and parse from the same verified handle."""

    path = _validate_contained_path(source_root, relative_path)
    before = path.lstat()
    stream = path.open("rb")
    try:
        opened = os.fstat(stream.fileno())
        if _identity(opened) != _identity(before) or opened.st_nlink != 1:
            raise SampleBatchEngineError("source identity changed during open")
        digest = hashlib.sha256()
        total = 0
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
            total += len(chunk)
        observed = digest.hexdigest()
        opened_after_hash = os.fstat(stream.fileno())
        current = path.lstat()
        if (
            total != expected_bytes
            or observed != expected_sha256
            or _identity(opened_after_hash) != _identity(opened)
            or _identity(current) != _identity(before)
            or _is_link_or_reparse(path, current)
        ):
            raise SampleBatchEngineError("same-handle source authority mismatch")
        stream.seek(0)
        yield VerifiedSource(
            stream=stream,
            path=path,
            relative_path=relative_path,
            size=total,
            sha256=observed,
        )
        opened_after_parse = os.fstat(stream.fileno())
        current_after_parse = path.lstat()
        if (
            _identity(opened_after_parse) != _identity(opened)
            or _identity(current_after_parse) != _identity(before)
            or _is_link_or_reparse(path, current_after_parse)
        ):
            raise SampleBatchEngineError("source changed during target parse")
    finally:
        stream.close()


def batch_cache_key(payload: Mapping[str, Any]) -> str:
    """Return the complete v2 batch cache key, including registered path."""

    required = {
        "raw_file_sha256",
        "raw_file_bytes",
        "raw_relative_path",
        "source_id",
        "source_version",
        "audit_config_sha256",
        "adapter_implementation_sha256",
        "core_implementation_sha256",
        "batch_engine_implementation_sha256",
        "artifact_schema_version",
        "dependency_versions",
    }
    if set(payload) != required:
        raise SampleBatchEngineError("batch cache key contract changed")
    relative_path = str(payload["raw_relative_path"])
    if not relative_path or Path(relative_path).is_absolute() or ".." in Path(
        relative_path
    ).parts:
        raise SampleBatchEngineError("batch cache key path is unsafe")
    return json_sha(dict(payload))


def validate_repo_external_path(
    *,
    repo_root: Path,
    local_root: Path,
    candidate: Path,
    allowed_relative_root: Path,
) -> Path:
    """Validate an existing or future local-only path without following links."""

    repo = _validate_root(repo_root, label="repository root")
    local = _validate_root(local_root, label="local root")
    allowed = local_root
    for part in allowed_relative_root.parts:
        if part in {"", ".", ".."}:
            raise SampleBatchEngineError("local allowed root is unsafe")
        allowed = allowed / part
        if allowed.exists():
            details = allowed.lstat()
            if not stat.S_ISDIR(details.st_mode) or _is_link_or_reparse(
                allowed, details
            ):
                raise SampleBatchEngineError("local allowed root contains a link")
        else:
            allowed.mkdir()
    allowed_resolved = allowed.resolve(strict=True)
    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(allowed_resolved) or resolved.is_relative_to(repo):
        raise SampleBatchEngineError("audit path escaped repo-external local root")
    current = allowed
    relative_parent = resolved.parent.relative_to(allowed_resolved)
    for part in relative_parent.parts:
        current = current / part
        if current.exists() and _is_link_or_reparse(current):
            raise SampleBatchEngineError("audit path parent contains a link")
    if not allowed_resolved.is_relative_to(local):
        raise SampleBatchEngineError("allowed audit root escaped local root")
    return resolved


def _validate_no_raw_target_schema(value: Any, *, trail: str = "root") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = str(key).strip().lower()
            if normalized in _FORBIDDEN_TARGET_FIELDS:
                raise SampleBatchEngineError(
                    f"forbidden raw-target field in artifact contract: {trail}.{key}"
                )
            if normalized == "schema_fields" and isinstance(child, list):
                fields = {str(field).strip().lower() for field in child}
                forbidden = fields & _FORBIDDEN_TARGET_FIELDS
                if forbidden:
                    raise SampleBatchEngineError(
                        "forbidden raw-target field in artifact schema: "
                        + ",".join(sorted(forbidden))
                    )
            _validate_no_raw_target_schema(child, trail=f"{trail}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _validate_no_raw_target_schema(child, trail=f"{trail}[{index}]")


def _verified_declared_tree(
    directory: Path,
    *,
    manifest_name: str,
    expected_names: Sequence[str],
    ignored_names: Sequence[str] = (),
) -> dict[str, Any]:
    expected = set(expected_names)
    if manifest_name not in expected or not expected:
        raise SampleBatchEngineError("manifest is absent from artifact allowlist")
    observed = {path.name for path in directory.iterdir()} - set(ignored_names)
    if observed != expected:
        raise SampleBatchEngineError("artifact tree differs from exact allowlist")
    for name in sorted(expected):
        path = directory / name
        details = path.lstat()
        if (
            Path(name).name != name
            or not stat.S_ISREG(details.st_mode)
            or details.st_nlink != 1
            or _is_link_or_reparse(path, details)
        ):
            raise SampleBatchEngineError("artifact allowlist contains unsafe file")
    payload = json.loads((directory / manifest_name).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SampleBatchEngineError("audit manifest is invalid")
    _validate_no_raw_target_schema(payload)
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise SampleBatchEngineError("audit manifest artifact contract is absent")
    declared = {manifest_name}
    for artifact in artifacts.values():
        if not isinstance(artifact, Mapping):
            raise SampleBatchEngineError("audit artifact record is invalid")
        _validate_no_raw_target_schema(artifact)
        name = str(artifact.get("path", ""))
        declared.add(name)
        path = directory / name
        if (
            name not in expected
            or int(artifact.get("bytes", -1)) != path.stat().st_size
            or str(artifact.get("sha256", "")) != sha256_path(path)
            or int(artifact.get("row_count", -1)) < 0
            or not artifact.get("schema_sha256")
        ):
            raise SampleBatchEngineError("declared audit artifact failed verification")
    if declared != expected:
        raise SampleBatchEngineError("allowlisted files are not exactly manifest-declared")
    return payload


def publish_fresh_declared_tree(
    *,
    staging: Path,
    output_dir: Path,
    manifest_name: str,
    artifact_names: Sequence[str],
    repo_root: Path,
    local_root: Path,
) -> dict[str, Any]:
    """Verify an exact artifact inventory and atomically publish it once."""

    output = validate_repo_external_path(
        repo_root=repo_root,
        local_root=local_root,
        candidate=output_dir,
        allowed_relative_root=Path("v2/audits"),
    )
    if output.exists():
        raise SampleBatchEngineError("refusing to overwrite audit output")
    names = tuple(sorted({manifest_name, *artifact_names}))
    payload = _verified_declared_tree(
        staging, manifest_name=manifest_name, expected_names=names
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging.replace(output)
    return payload


def publish_batch_cache(
    *,
    source_dir: Path,
    cache_root: Path,
    cache_key_payload: Mapping[str, Any],
    manifest_name: str,
    artifact_names: Sequence[str],
    repo_root: Path,
    local_root: Path,
) -> Path:
    """Copy only manifest-declared artifacts into an immutable content cache."""

    cache = validate_repo_external_path(
        repo_root=repo_root,
        local_root=local_root,
        candidate=cache_root,
        allowed_relative_root=Path("v2/cache"),
    )
    cache.mkdir(parents=True, exist_ok=True)
    key = batch_cache_key(cache_key_payload)
    final = cache / key
    names = tuple(sorted({manifest_name, *artifact_names}))
    _verified_declared_tree(source_dir, manifest_name=manifest_name, expected_names=names)
    if final.exists():
        _verify_batch_cache_entry(final, expected_key=key)
        return final
    staging = Path(tempfile.mkdtemp(prefix=f".{key}.staging-", dir=cache))
    try:
        files = []
        for name in names:
            shutil.copyfile(source_dir / name, staging / name)
            files.append(
                {
                    "path": name,
                    "bytes": (staging / name).stat().st_size,
                    "sha256": sha256_path(staging / name),
                }
            )
        cache_manifest = {
            "schema_version": BATCH_ENGINE_SCHEMA_VERSION,
            "cache_key": key,
            "cache_key_payload": dict(cache_key_payload),
            "audit_manifest_path": manifest_name,
            "files": files,
        }
        (staging / "cache_manifest.json").write_text(
            json.dumps(cache_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging.replace(final)
        _verify_batch_cache_entry(final, expected_key=key)
        return final
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _verify_batch_cache_entry(entry: Path, *, expected_key: str) -> dict[str, Any]:
    details = entry.lstat()
    if (
        entry.name != expected_key
        or not stat.S_ISDIR(details.st_mode)
        or _is_link_or_reparse(entry, details)
    ):
        raise SampleBatchEngineError("batch cache entry identity changed")
    cache_manifest_path = entry / "cache_manifest.json"
    manifest_details = cache_manifest_path.lstat()
    if (
        not stat.S_ISREG(manifest_details.st_mode)
        or manifest_details.st_nlink != 1
        or _is_link_or_reparse(cache_manifest_path, manifest_details)
    ):
        raise SampleBatchEngineError("batch cache manifest is unsafe")
    payload = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
    if (
        payload.get("schema_version") != BATCH_ENGINE_SCHEMA_VERSION
        or payload.get("cache_key") != expected_key
        or batch_cache_key(payload.get("cache_key_payload", {})) != expected_key
    ):
        raise SampleBatchEngineError("batch cache manifest key mismatch")
    records = payload.get("files")
    if not isinstance(records, list) or not records:
        raise SampleBatchEngineError("batch cache inventory is empty")
    names = []
    for record in records:
        name = str(record.get("path", ""))
        names.append(name)
        path = entry / name
        file_details = path.lstat()
        if (
            Path(name).name != name
            or not stat.S_ISREG(file_details.st_mode)
            or file_details.st_nlink != 1
            or _is_link_or_reparse(path, file_details)
            or file_details.st_size != int(record.get("bytes", -1))
            or sha256_path(path) != record.get("sha256")
        ):
            raise SampleBatchEngineError("batch cache artifact verification failed")
    expected_names = tuple(sorted(names))
    observed = {path.name for path in entry.iterdir()}
    if observed != {*expected_names, "cache_manifest.json"}:
        raise SampleBatchEngineError("batch cache contains undeclared files")
    _verified_declared_tree(
        entry,
        manifest_name=str(payload.get("audit_manifest_path", "")),
        expected_names=expected_names,
        ignored_names=("cache_manifest.json",),
    )
    return payload


def materialize_batch_cache(
    *,
    cache_root: Path,
    cache_key_payload: Mapping[str, Any],
    output_dir: Path,
    repo_root: Path,
    local_root: Path,
) -> dict[str, Any] | None:
    """Verify a hit and atomically publish its declared artifacts to fresh output."""

    cache = validate_repo_external_path(
        repo_root=repo_root,
        local_root=local_root,
        candidate=cache_root,
        allowed_relative_root=Path("v2/cache"),
    )
    key = batch_cache_key(cache_key_payload)
    entry = cache / key
    if not entry.exists():
        return None
    payload = _verify_batch_cache_entry(entry, expected_key=key)
    output = validate_repo_external_path(
        repo_root=repo_root,
        local_root=local_root,
        candidate=output_dir,
        allowed_relative_root=Path("v2/audits"),
    )
    if output.exists():
        raise SampleBatchEngineError("refusing to overwrite cached audit output")
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        for record in payload["files"]:
            target = staging / record["path"]
            shutil.copyfile(entry / record["path"], target)
            if (
                target.stat().st_size != int(record["bytes"])
                or sha256_path(target) != record["sha256"]
            ):
                raise SampleBatchEngineError("batch cache copy verification failed")
        staging.replace(output)
        return json.loads(
            (output / payload["audit_manifest_path"]).read_text(encoding="utf-8")
        )
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def parse_seabass_header(
    stream: BinaryIO,
    *,
    target_relevant_keys: Iterable[str] = ("fields", "units", "delimiter", "missing"),
    maximum_header_bytes: int = 1024 * 1024,
) -> tuple[dict[str, str], int]:
    """Parse a SeaBASS header and fail on duplicate target-relevant keys."""

    stream.seek(0)
    header: dict[str, str] = {}
    target_keys = {key.casefold() for key in target_relevant_keys}
    total = 0
    saw_begin = False
    while True:
        raw = stream.readline()
        if not raw:
            raise SampleBatchEngineError("SeaBASS end_header marker is missing")
        total += len(raw)
        if total > maximum_header_bytes:
            raise SampleBatchEngineError("SeaBASS header exceeds bounded size")
        try:
            line = raw.decode("utf-8-sig" if total == len(raw) else "utf-8").strip()
        except UnicodeDecodeError as exc:
            raise SampleBatchEngineError("SeaBASS header is not UTF-8") from exc
        if line.casefold() == "/begin_header":
            saw_begin = True
            continue
        if line.casefold() in {"/end_header", "/end_header@"}:
            if not saw_begin:
                raise SampleBatchEngineError("SeaBASS begin_header marker is missing")
            return header, total
        if not line.startswith("/") or "=" not in line:
            continue
        key, value = line[1:].split("=", 1)
        normalized = key.strip().casefold()
        if normalized in header and normalized in target_keys:
            raise SampleBatchEngineError(
                f"duplicate target-relevant SeaBASS header key: {normalized}"
            )
        header.setdefault(normalized, value.strip())


def bounded_parallel_map(
    worker: Callable[[_T], _R],
    items: Iterable[_T],
    *,
    max_workers: int,
    max_in_flight: int,
) -> Iterator[tuple[_T, _R]]:
    """Run a bounded worker pool, cancelling pending work on first failure."""

    if max_workers < 1 or max_in_flight < max_workers:
        raise SampleBatchEngineError("bounded worker limits are invalid")
    iterator = iter(items)
    futures: dict[Future[_R], _T] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        try:
            while len(futures) < max_in_flight:
                try:
                    item = next(iterator)
                except StopIteration:
                    break
                futures[executor.submit(worker, item)] = item
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    item = futures.pop(future)
                    yield item, future.result()
                    try:
                        next_item = next(iterator)
                    except StopIteration:
                        continue
                    futures[executor.submit(worker, next_item)] = next_item
        except Exception:
            for future in futures:
                future.cancel()
            raise

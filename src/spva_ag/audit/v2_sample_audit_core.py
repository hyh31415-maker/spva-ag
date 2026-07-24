"""Shared fail-closed primitives for replayable v2 sample-audit batches.

Source adapters own format-specific structure and scientific semantics.  This
module owns reusable mechanics: canonical value classes, same-handle hashing,
deterministic duplicate candidates, artifact descriptors, fresh atomic
publication, and a verified repo-external content-addressed cache.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import shutil
import stat
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, BinaryIO, Mapping, Sequence


class SampleAuditCoreError(RuntimeError):
    """Raised when a shared sample-audit safety invariant fails."""


@dataclass(frozen=True)
class ExactDuplicateSpec:
    """Declare a digest field that forms an exact-duplicate relation."""

    cluster_type: str
    digest_field: str


_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
CACHE_SCHEMA_VERSION = 1


def _is_link_or_reparse(path: Path, details: os.stat_result | None = None) -> bool:
    observed = details if details is not None else path.lstat()
    return stat.S_ISLNK(observed.st_mode) or bool(
        getattr(observed, "st_file_attributes", 0) & _REPARSE_POINT
    )


def sha256_path(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def canonical_scalar(value: Any) -> str:
    """Return a typed canonical token suitable for hashing, never display."""

    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool:true" if value else "bool:false"
    if isinstance(value, float):
        if math.isnan(value):
            return "float:nan"
        if math.isinf(value):
            return "float:+inf" if value > 0 else "float:-inf"
        return f"float:{value.hex()}"
    if isinstance(value, int):
        return f"int:{value}"
    if isinstance(value, datetime):
        return f"datetime:{value.isoformat()}"
    if isinstance(value, date):
        return f"date:{value.isoformat()}"
    if isinstance(value, time):
        return f"time:{value.isoformat()}"
    return f"str:{str(value)}"


def canonical_value_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_scalar(value).encode("utf-8")).hexdigest()


def keyed_canonical_value_hmac_sha256(key: bytes, value: Any) -> str:
    if len(key) < 32:
        raise SampleAuditCoreError("private value-digest key is too short")
    return hmac.new(
        key, canonical_scalar(value).encode("utf-8"), hashlib.sha256
    ).hexdigest()


def classify_numeric_target(
    value: Any,
    *,
    missing_tokens: set[str],
    sentinels: set[float],
    formula_prefix: str = "=",
) -> tuple[float | None, str, list[str]]:
    """Classify one target without clipping, imputing, or evaluating formulas."""

    if value is None:
        return None, "missing", ["missing_or_blank_target_value"]
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.casefold() in missing_tokens:
            return None, "missing", ["missing_or_blank_target_value"]
        if stripped.startswith(formula_prefix):
            return None, "formula", ["formula_target_value_not_evaluated"]
        try:
            number = float(stripped)
        except ValueError:
            return None, "parse_failure", ["target_value_parse_failure"]
    elif isinstance(value, bool):
        return None, "parse_failure", ["boolean_target_value_invalid"]
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        return None, "parse_failure", ["target_value_parse_failure"]
    if not math.isfinite(number):
        return None, "non_finite", ["non_finite_target_value"]
    if number in sentinels:
        return None, "sentinel", ["possible_undeclared_numeric_sentinel"]
    if number < 0:
        return (
            number,
            "negative",
            [
                "negative_target_value_not_clipped",
                "negative_source_semantics_unresolved",
            ],
        )
    if number == 0:
        return number, "zero", ["zero_target_value_not_log_eligible"]
    return number, "positive", []


def verify_same_handle_sha_size(
    stream: BinaryIO,
    *,
    expected_bytes: int,
    expected_sha256: str,
    error_type: type[RuntimeError] = SampleAuditCoreError,
    chunk_bytes: int = 1024 * 1024,
) -> tuple[str, int]:
    """Hash one already-open handle and return it to offset zero."""

    digest = hashlib.sha256()
    total = 0
    stream.seek(0)
    for chunk in iter(lambda: stream.read(chunk_bytes), b""):
        digest.update(chunk)
        total += len(chunk)
    stream.seek(0)
    observed = digest.hexdigest()
    if total != expected_bytes or observed != expected_sha256:
        raise error_type("same-handle input identity mismatch")
    return observed, total


def materialize_verified_input(
    *,
    source_path: Path,
    expected_sha256: str,
    cache_root: Path,
    repo_root: Path,
    local_root: Path,
    error_type: type[RuntimeError] = SampleAuditCoreError,
) -> Path:
    """Hash and copy one authority through the same handle into immutable cache."""

    _validate_cache_root(cache_root, repo_root=repo_root, local_root=local_root)
    before = source_path.lstat()
    if (
        not stat.S_ISREG(before.st_mode)
        or _is_link_or_reparse(source_path, before)
        or before.st_nlink != 1
    ):
        raise error_type("verified input is not a single-link regular file")
    final_dir = cache_root / expected_sha256
    final_path = final_dir / "payload.bin"
    if final_dir.exists():
        final_dir_details = final_dir.lstat()
        final_path_details = final_path.lstat() if final_path.exists() else None
        if (
            not stat.S_ISDIR(final_dir_details.st_mode)
            or _is_link_or_reparse(final_dir, final_dir_details)
            or final_path_details is None
            or not stat.S_ISREG(final_path_details.st_mode)
            or _is_link_or_reparse(final_path, final_path_details)
            or final_path_details.st_nlink != 1
            or sha256_path(final_path) != expected_sha256
        ):
            raise error_type("verified input cache is corrupt")
        return final_path
    staging = Path(
        tempfile.mkdtemp(prefix=f".{expected_sha256}.staging-", dir=cache_root)
    )
    try:
        staged_path = staging / "payload.bin"
        digest = hashlib.sha256()
        with source_path.open("rb") as source, staged_path.open("xb") as target:
            descriptor_before = source_path.stat()
            opened = source.fileno()
            opened_before = Path(source_path).stat()
            if (descriptor_before.st_dev, descriptor_before.st_ino) != (
                before.st_dev,
                before.st_ino,
            ) or (opened_before.st_dev, opened_before.st_ino) != (
                before.st_dev,
                before.st_ino,
            ):
                raise error_type("verified input changed before copy")
            descriptor = os.fstat(opened)
            if (descriptor.st_dev, descriptor.st_ino, descriptor.st_size) != (
                before.st_dev,
                before.st_ino,
                before.st_size,
            ) or descriptor.st_nlink != 1:
                raise error_type("verified input handle identity mismatch")
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
                target.write(chunk)
            descriptor_after = os.fstat(opened)
        after = source_path.lstat()
        if (
            (descriptor_after.st_dev, descriptor_after.st_ino, descriptor_after.st_size)
            != (before.st_dev, before.st_ino, before.st_size)
            or (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            != (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            or after.st_nlink != 1
            or _is_link_or_reparse(source_path, after)
            or digest.hexdigest() != expected_sha256
            or sha256_path(staged_path) != expected_sha256
        ):
            raise error_type("verified input changed during copy")
        if final_dir.exists():
            raise error_type("verified input cache appeared during publish")
        staging.replace(final_dir)
        return final_path
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def build_exact_duplicate_clusters(
    rows: Sequence[Mapping[str, Any]],
    *,
    specs: Sequence[ExactDuplicateSpec],
    locator_field: str,
    locator_namespace: str,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], str]]:
    """Build deterministic exact clusters without retaining cell objects."""

    clusters: list[dict[str, Any]] = []
    assignments: dict[tuple[str, str], str] = {}
    for spec in specs:
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for row in rows:
            digest = str(row.get(spec.digest_field, ""))
            if digest:
                groups.setdefault(digest, []).append(row)
        for digest, members in sorted(groups.items()):
            if len(members) < 2:
                continue
            locators = sorted(int(member[locator_field]) for member in members)
            cluster_id = json_sha([spec.cluster_type, digest])
            clusters.append(
                {
                    "cluster_type": spec.cluster_type,
                    "cluster_id_sha256": cluster_id,
                    "member_count": len(members),
                    "member_locators": json.dumps(locators, separators=(",", ":")),
                    "member_locator_set_sha256": json_sha(
                        [[locator_namespace, locator] for locator in locators]
                    ),
                    "candidate_leakage_review_only": True,
                    "automatic_exclusion": False,
                    "formal_split_authority": False,
                }
            )
            assignments[(spec.cluster_type, digest)] = cluster_id
    clusters.sort(key=lambda row: (row["cluster_type"], row["cluster_id_sha256"]))
    return clusters, assignments


def _ecef_km(latitude: float, longitude: float) -> tuple[float, float, float]:
    radius_km = 6371.0088
    phi = math.radians(latitude)
    lam = math.radians(longitude)
    cosine = math.cos(phi)
    return (
        radius_km * cosine * math.cos(lam),
        radius_km * cosine * math.sin(lam),
        radius_km * math.sin(phi),
    )


def _haversine_km(
    latitude_a: float,
    longitude_a: float,
    latitude_b: float,
    longitude_b: float,
) -> float:
    radius_km = 6371.0088
    phi_a, phi_b = math.radians(latitude_a), math.radians(latitude_b)
    delta_phi = phi_b - phi_a
    delta_lambda = math.radians(longitude_b - longitude_a)
    term = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi_a) * math.cos(phi_b) * math.sin(delta_lambda / 2) ** 2
    )
    return 2 * radius_km * math.asin(min(1.0, math.sqrt(term)))


def deterministic_near_duplicate_pairs(
    records: Sequence[Mapping[str, Any]],
    *,
    locator_field: str,
    datetime_field: str,
    latitude_field: str,
    longitude_field: str,
    depth_field: str,
    time_seconds: float,
    distance_km: float,
    depth_absolute: float,
    depth_relative_fraction: float,
) -> list[dict[str, Any]]:
    """Generate exact-threshold pairs via deterministic time/ECEF buckets.

    Adjacent time and 3-D Cartesian buckets are searched.  Any pair within the
    configured time and great-circle thresholds must occupy the same or an
    adjacent bucket on every indexed dimension, so threshold candidates are not
    omitted.  Dense buckets may necessarily emit O(n^2) pairs when the valid
    result itself is O(n^2), but no global all-pairs scan is performed.
    """

    indexed: list[dict[str, Any]] = []
    for row in records:
        if not row.get(datetime_field):
            continue
        try:
            stamp = datetime.fromisoformat(str(row[datetime_field]))
            latitude = float(row[latitude_field])
            longitude = float(row[longitude_field])
            depth = float(row[depth_field])
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in (latitude, longitude, depth)):
            continue
        x, y, z = _ecef_km(latitude, longitude)
        if stamp.tzinfo is None:
            epoch_seconds = (stamp - datetime(1970, 1, 1)).total_seconds()
        else:
            epoch_seconds = stamp.timestamp()
        indexed.append(
            {
                "locator": int(row[locator_field]),
                "stamp": stamp,
                "epoch_seconds": epoch_seconds,
                "latitude": latitude,
                "longitude": longitude,
                "depth": depth,
                "xyz": (x, y, z),
            }
        )
    indexed.sort(key=lambda row: (row["epoch_seconds"], row["locator"]))
    buckets: dict[tuple[int, int, int, int], list[dict[str, Any]]] = {}
    pairs: list[dict[str, Any]] = []
    for row in indexed:
        time_bin = math.floor(row["epoch_seconds"] / time_seconds)
        x_bin, y_bin, z_bin = (math.floor(value / distance_km) for value in row["xyz"])
        for delta_time in (-1, 0, 1):
            for delta_x in (-1, 0, 1):
                for delta_y in (-1, 0, 1):
                    for delta_z in (-1, 0, 1):
                        key = (
                            time_bin + delta_time,
                            x_bin + delta_x,
                            y_bin + delta_y,
                            z_bin + delta_z,
                        )
                        for other in buckets.get(key, []):
                            time_delta = abs(
                                row["epoch_seconds"] - other["epoch_seconds"]
                            )
                            if time_delta > time_seconds:
                                continue
                            separation = _haversine_km(
                                row["latitude"],
                                row["longitude"],
                                other["latitude"],
                                other["longitude"],
                            )
                            if separation > distance_km:
                                continue
                            depth_delta = abs(row["depth"] - other["depth"])
                            allowed_depth = max(
                                depth_absolute,
                                depth_relative_fraction
                                * max(abs(row["depth"]), abs(other["depth"])),
                            )
                            if depth_delta > allowed_depth:
                                continue
                            left, right = sorted(
                                [int(row["locator"]), int(other["locator"])]
                            )
                            pairs.append(
                                {
                                    "left_locator": left,
                                    "right_locator": right,
                                    "time_delta_seconds": time_delta,
                                    "distance_km": separation,
                                    "depth_delta_m": depth_delta,
                                }
                            )
        buckets.setdefault((time_bin, x_bin, y_bin, z_bin), []).append(row)
    pairs.sort(key=lambda row: (row["left_locator"], row["right_locator"]))
    return pairs


def connected_components_from_pairs(
    pairs: Sequence[Mapping[str, Any]],
    *,
    left_field: str,
    right_field: str,
) -> list[list[int]]:
    """Return deterministic non-singleton connected components from pair edges."""

    parent: dict[int, int] = {}

    def find(item: int) -> int:
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left == root_right:
            return
        smaller, larger = sorted([root_left, root_right])
        parent[larger] = smaller

    for pair in pairs:
        union(int(pair[left_field]), int(pair[right_field]))
    groups: dict[int, list[int]] = {}
    for item in sorted(parent):
        groups.setdefault(find(item), []).append(item)
    components = [sorted(members) for members in groups.values() if len(members) > 1]
    components.sort(key=lambda members: (members[0], len(members), members))
    return components


def build_artifact_record(
    *,
    path: Path,
    row_count: int,
    grain: str,
    schema_fields: Sequence[str],
    storage_class: str,
    retention_rule: str,
) -> dict[str, Any]:
    suffixes = "".join(path.suffixes).removeprefix(".")
    return {
        "path": path.name,
        "sha256": sha256_path(path),
        "bytes": path.stat().st_size,
        "format": suffixes,
        "grain": grain,
        "schema_version": 1,
        "schema_fields": list(schema_fields),
        "schema_sha256": json_sha(list(schema_fields)),
        "row_count": row_count,
        "storage_class": storage_class,
        "retention_rule": retention_rule,
    }


def cache_key(payload: Mapping[str, Any]) -> str:
    required = {
        "raw_file_sha256",
        "raw_file_bytes",
        "source_id",
        "source_version",
        "audit_config_sha256",
        "adapter_implementation_sha256",
        "core_implementation_sha256",
        "artifact_schema_version",
        "dependency_versions",
    }
    if set(payload) != required:
        raise SampleAuditCoreError("content cache key contract changed")
    return json_sha(dict(payload))


def validate_repo_external_subroot(
    *,
    repo_root: Path,
    local_root: Path,
    path: Path,
    allowed_relative_root: Path,
) -> Path:
    """Validate a local-only directory without resolving away root links."""

    for lexical in (repo_root, local_root):
        details = lexical.lstat()
        if lexical.is_symlink() or bool(
            getattr(details, "st_file_attributes", 0) & _REPARSE_POINT
        ):
            raise SampleAuditCoreError("repo/local root is a link or reparse point")
    repo = repo_root.resolve(strict=True)
    local = local_root.resolve(strict=True)
    allowed = local / allowed_relative_root
    current = local
    for part in allowed_relative_root.parts:
        current = current / part
        if current.exists():
            details = current.lstat()
            if current.is_symlink() or bool(
                getattr(details, "st_file_attributes", 0) & _REPARSE_POINT
            ):
                raise SampleAuditCoreError("local private root contains a link")
        else:
            current.mkdir()
    allowed = allowed.resolve(strict=True)
    candidate = path.resolve(strict=False)
    if not candidate.is_relative_to(allowed) or candidate.is_relative_to(repo):
        raise SampleAuditCoreError("private path escaped its repo-external local root")
    parent = candidate if candidate.exists() else candidate.parent
    relative = parent.relative_to(allowed)
    current = allowed
    for part in relative.parts:
        current = current / part
        if current.exists():
            details = current.lstat()
            if current.is_symlink() or bool(
                getattr(details, "st_file_attributes", 0) & _REPARSE_POINT
            ):
                raise SampleAuditCoreError("private path contains a link")
    return candidate


def _validate_cache_root(
    cache_root: Path, *, repo_root: Path, local_root: Path
) -> None:
    validate_repo_external_subroot(
        repo_root=repo_root,
        local_root=local_root,
        path=cache_root,
        allowed_relative_root=Path("v2/cache"),
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    details = cache_root.lstat()
    if (
        not stat.S_ISDIR(details.st_mode)
        or bool(getattr(details, "st_file_attributes", 0) & _REPARSE_POINT)
        or cache_root.is_symlink()
    ):
        raise SampleAuditCoreError("content cache root is not a regular directory")


def _verified_cache_manifest(entry: Path, expected_key: str) -> dict[str, Any]:
    entry_details = entry.lstat()
    if (
        entry.name != expected_key
        or not stat.S_ISDIR(entry_details.st_mode)
        or _is_link_or_reparse(entry, entry_details)
    ):
        raise SampleAuditCoreError("content cache entry identity changed")
    manifest_path = entry / "cache_manifest.json"
    details = manifest_path.lstat()
    if (
        not stat.S_ISREG(details.st_mode)
        or details.st_nlink != 1
        or _is_link_or_reparse(manifest_path, details)
    ):
        raise SampleAuditCoreError("content cache manifest is not a regular file")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        payload.get("schema_version") != CACHE_SCHEMA_VERSION
        or payload.get("cache_key") != expected_key
        or cache_key(payload.get("cache_key_payload", {})) != expected_key
    ):
        raise SampleAuditCoreError("content cache manifest key mismatch")
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        raise SampleAuditCoreError("content cache file inventory is empty")
    names: set[str] = set()
    file_records: dict[str, Mapping[str, Any]] = {}
    for record in files:
        name = str(record.get("path", ""))
        if not name or Path(name).name != name or name == "cache_manifest.json":
            raise SampleAuditCoreError("content cache artifact name is unsafe")
        if name in names:
            raise SampleAuditCoreError("content cache artifact is duplicated")
        names.add(name)
        file_records[name] = record
        path = entry / name
        file_details = path.lstat()
        if (
            not stat.S_ISREG(file_details.st_mode)
            or file_details.st_nlink != 1
            or _is_link_or_reparse(path, file_details)
            or file_details.st_size != int(record["bytes"])
            or sha256_path(path) != record["sha256"]
        ):
            raise SampleAuditCoreError("content cache artifact verification failed")
    audit_manifest_name = str(payload.get("audit_manifest_path", ""))
    if audit_manifest_name not in file_records:
        raise SampleAuditCoreError("content cache audit manifest is missing")
    audit_manifest = json.loads(
        (entry / audit_manifest_name).read_text(encoding="utf-8")
    )
    if not isinstance(audit_manifest, dict):
        raise SampleAuditCoreError("content cache audit manifest is invalid")
    artifacts = audit_manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise SampleAuditCoreError("content cache artifact contract is absent")
    for artifact in artifacts.values():
        name = str(artifact.get("path", ""))
        record = file_records.get(name)
        if (
            record is None
            or record.get("sha256") != artifact.get("sha256")
            or int(record.get("bytes", -1)) != int(artifact.get("bytes", -2))
            or int(artifact.get("row_count", -1)) < 0
            or not artifact.get("schema_sha256")
        ):
            raise SampleAuditCoreError("content cache artifact manifest drifted")
    return payload


def publish_content_cache(
    *,
    source_dir: Path,
    cache_root: Path,
    cache_key_payload: Mapping[str, Any],
    repo_root: Path,
    local_root: Path,
    audit_manifest_name: str,
) -> Path:
    """Atomically publish a complete output tree under its content key."""

    _validate_cache_root(cache_root, repo_root=repo_root, local_root=local_root)
    key = cache_key(cache_key_payload)
    final = cache_root / key
    if final.exists():
        _verified_cache_manifest(final, key)
        return final
    staging = Path(tempfile.mkdtemp(prefix=f".{key}.staging-", dir=cache_root))
    try:
        files: list[dict[str, Any]] = []
        for path in sorted(source_dir.iterdir(), key=lambda item: item.name):
            details = path.lstat()
            if (
                not stat.S_ISREG(details.st_mode)
                or _is_link_or_reparse(path, details)
            ):
                raise SampleAuditCoreError(
                    "cache source contains a non-regular artifact"
                )
            target = staging / path.name
            shutil.copyfile(path, target)
            files.append(
                {
                    "path": path.name,
                    "bytes": target.stat().st_size,
                    "sha256": sha256_path(target),
                }
            )
        manifest = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_key": key,
            "cache_key_payload": dict(cache_key_payload),
            "audit_manifest_path": audit_manifest_name,
            "files": files,
        }
        (staging / "cache_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if final.exists():
            raise SampleAuditCoreError("content cache entry appeared during publish")
        staging.replace(final)
        _verified_cache_manifest(final, key)
        return final
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def materialize_content_cache(
    *,
    cache_root: Path,
    cache_key_payload: Mapping[str, Any],
    output_dir: Path,
    manifest_name: str,
    repo_root: Path,
    local_root: Path,
) -> dict[str, Any] | None:
    """Verify and atomically copy a cache hit into one fresh audit output."""

    _validate_cache_root(cache_root, repo_root=repo_root, local_root=local_root)
    validate_repo_external_subroot(
        repo_root=repo_root,
        local_root=local_root,
        path=output_dir,
        allowed_relative_root=Path("v2/audits"),
    )
    key = cache_key(cache_key_payload)
    entry = cache_root / key
    if not entry.exists():
        return None
    cache_manifest = _verified_cache_manifest(entry, key)
    if output_dir.exists():
        raise SampleAuditCoreError("refusing to overwrite cached audit output")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent)
    )
    try:
        for record in cache_manifest["files"]:
            source = entry / record["path"]
            target = staging / record["path"]
            shutil.copyfile(source, target)
            if (
                target.stat().st_size != int(record["bytes"])
                or sha256_path(target) != record["sha256"]
            ):
                raise SampleAuditCoreError("cache materialization verification failed")
        if output_dir.exists():
            raise SampleAuditCoreError("cached output appeared during publish")
        staging.replace(output_dir)
        manifest_path = output_dir / manifest_name
        if not manifest_path.is_file():
            raise SampleAuditCoreError("cached audit manifest is missing")
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise SampleAuditCoreError("cached audit manifest is invalid")
        return payload
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def publish_fresh_tree(
    *,
    staging: Path,
    output_dir: Path,
    error_type: type[RuntimeError] = SampleAuditCoreError,
) -> None:
    if output_dir.exists():
        raise error_type("refusing to overwrite audit output")
    staging.replace(output_dir)

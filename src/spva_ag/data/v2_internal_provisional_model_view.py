"""Materialize the v2 internal-provisional target/model view and split authority."""

from __future__ import annotations

import csv
import hashlib
import inspect
import io
import json
import math
import os
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from openpyxl import load_workbook

from spva_ag.audit.v2_bco_nomad_seabass_sample_audit import (
    SEABASS_LONG_OBSERVATION_FIELDS,
    parse_seabass_header,
)
from spva_ag.audit.v2_sample_audit_core import json_sha, sha256_path
from spva_ag.data.build_model_view import TARGET_COLUMNS, TARGET_WAVELENGTHS
from spva_ag.models.spva_ag_v1 import DEFAULT_DYNAMIC_FEATURES, DEFAULT_STATIC_FEATURES


class InternalProvisionalModelViewError(RuntimeError):
    """Raised when model-view materialization cannot preserve the frozen contract."""


ACCEPTED_M_INVERSE_UNITS = {"1/m", "m-1", "m^-1", "1/meter", "1/meters"}


def _load_yaml(path: Path) -> Mapping[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise InternalProvisionalModelViewError("model-view config is not a mapping")
    binding = payload.get("extends")
    if binding is None:
        return payload
    if not isinstance(binding, Mapping):
        raise InternalProvisionalModelViewError("model-view config extension is invalid")
    base_name = str(binding.get("file") or "")
    relative = Path(base_name)
    if not base_name or relative.name != base_name or relative.is_absolute():
        raise InternalProvisionalModelViewError("model-view base config path is unsafe")
    base_path = path.parent / relative
    expected_sha256 = str(binding.get("sha256") or "")
    if not base_path.is_file() or sha256_path(base_path) != expected_sha256:
        raise InternalProvisionalModelViewError("model-view base config hash mismatch")
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    if not isinstance(base, Mapping) or base.get("extends") is not None:
        raise InternalProvisionalModelViewError("model-view base config is invalid")
    overrides = payload.get("overrides")
    if not isinstance(overrides, Mapping):
        raise InternalProvisionalModelViewError("model-view overrides are absent")

    def merge(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
        merged = dict(left)
        for key, value in right.items():
            if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
                merged[key] = merge(merged[key], value)
            else:
                merged[key] = value
        return merged

    merged = merge(base, overrides)
    merged["_config_lineage"] = {
        "base_file": base_name,
        "base_sha256": expected_sha256,
        "mode": "hash_bound_overlay",
    }
    return merged


def _verify_manifest(path: Path, expected_sha256: str) -> Mapping[str, Any]:
    if not path.is_file() or sha256_path(path) != expected_sha256:
        raise InternalProvisionalModelViewError(f"manifest hash mismatch: {path.name}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise InternalProvisionalModelViewError("manifest is not an object")
    return payload


def _artifact(root: Path, manifest: Mapping[str, Any], name: str) -> Path:
    artifacts = manifest.get("artifacts")
    record = artifacts.get(name) if isinstance(artifacts, Mapping) else None
    if not isinstance(record, Mapping):
        raise InternalProvisionalModelViewError(f"authority artifact absent: {name}")
    relative = Path(str(record.get("path") or ""))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise InternalProvisionalModelViewError("authority artifact path is unsafe")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise InternalProvisionalModelViewError("authority artifact escapes root")
    if (
        not path.is_file()
        or path.stat().st_size != int(record.get("bytes", -1))
        or sha256_path(path) != str(record.get("sha256") or "")
    ):
        raise InternalProvisionalModelViewError(f"authority artifact invalid: {name}")
    return path


def _source_path(raw_root: Path, relative_text: str) -> Path:
    relative = Path(relative_text)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise InternalProvisionalModelViewError("raw target relative path is unsafe")
    path = (raw_root / relative).resolve()
    if not path.is_relative_to(raw_root.resolve()) or not path.is_file():
        raise InternalProvisionalModelViewError(
            f"raw target parent is missing: {relative.as_posix()}"
        )
    return path


def _verified_payload(path: Path, expected_sha256: str) -> bytes:
    with path.open("rb") as stream:
        payload = stream.read()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise InternalProvisionalModelViewError(
            f"raw target parent hash mismatch: {path.name}"
        )
    return payload


def _float(value: Any) -> float | None:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _target_column(wavelength: float) -> int | None:
    rounded = int(round(wavelength))
    if abs(wavelength - rounded) > 1.0e-9 or not 275 <= rounded <= 500:
        return None
    return rounded - 275


def _finalize_raw_spectrum(
    points: list[tuple[float, float]],
    recovery_policy: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Aggregate native support and optionally interpolate strictly within its hull."""

    row_values = np.full(len(TARGET_COLUMNS), np.nan, dtype=np.float32)
    observed = np.zeros(len(TARGET_COLUMNS), dtype=bool)
    interpolated = np.zeros(len(TARGET_COLUMNS), dtype=bool)
    grouped: dict[float, list[float]] = defaultdict(list)
    rejected_values = 0
    for wavelength, value in points:
        if (
            not math.isfinite(wavelength)
            or not 275.0 <= wavelength <= 500.0
            or not math.isfinite(value)
            or value <= 0.0
        ):
            rejected_values += 1
            continue
        grouped[float(wavelength)].append(float(value))
    support = [
        (wavelength, math.fsum(sorted(values)) / len(values))
        for wavelength, values in sorted(grouped.items())
    ]
    duplicate_groups = sum(len(values) > 1 for values in grouped.values())
    duplicate_replicates = sum(max(0, len(values) - 1) for values in grouped.values())
    duplicate_max_range = max(
        (max(values) - min(values) for values in grouped.values() if len(values) > 1),
        default=0.0,
    )
    for wavelength, value in support:
        column = _target_column(wavelength)
        if column is not None:
            row_values[column] = np.float32(value)
            observed[column] = True

    span = support[-1][0] - support[0][0] if len(support) >= 2 else 0.0
    maximum_used_gap = 0.0
    if recovery_policy is not None and bool(
        recovery_policy.get("within_observed_hull_interpolation", False)
    ):
        minimum_support = int(recovery_policy["minimum_raw_positive_support_points"])
        minimum_span = float(recovery_policy["minimum_raw_support_span_nm"])
        maximum_gap = float(recovery_policy["maximum_bracketing_gap_nm"])
        if len(support) >= minimum_support and span >= minimum_span:
            for (left_wavelength, left_value), (right_wavelength, right_value) in zip(
                support[:-1], support[1:], strict=True
            ):
                gap = right_wavelength - left_wavelength
                if gap <= 0.0 or gap > maximum_gap:
                    continue
                start = max(275, math.ceil(left_wavelength))
                stop = min(500, math.floor(right_wavelength))
                for wavelength in range(start, stop + 1):
                    column = wavelength - 275
                    if observed[column] or not left_wavelength < wavelength < right_wavelength:
                        continue
                    fraction = (wavelength - left_wavelength) / gap
                    value = left_value + fraction * (right_value - left_value)
                    if math.isfinite(value) and value > 0.0:
                        row_values[column] = np.float32(value)
                        interpolated[column] = True
                        maximum_used_gap = max(maximum_used_gap, gap)
    training = observed | interpolated
    sensitivity: dict[str, int] = {}
    if recovery_policy is not None:
        sensitivity_allowed = (
            len(support)
            >= int(recovery_policy["minimum_raw_positive_support_points"])
            and span >= float(recovery_policy["minimum_raw_support_span_nm"])
        )
        for raw_threshold in recovery_policy.get(
            "sensitivity_maximum_bracketing_gaps_nm", []
        ):
            threshold = float(raw_threshold)
            candidate_columns: set[int] = set()
            pairs = zip(support[:-1], support[1:], strict=True) if sensitivity_allowed else ()
            for (left_wavelength, _), (right_wavelength, _) in pairs:
                gap = right_wavelength - left_wavelength
                if gap <= 0.0 or gap > threshold:
                    continue
                for wavelength in range(
                    max(275, math.ceil(left_wavelength)),
                    min(500, math.floor(right_wavelength)) + 1,
                ):
                    column = wavelength - 275
                    if not observed[column] and left_wavelength < wavelength < right_wavelength:
                        candidate_columns.add(column)
            label = str(raw_threshold).replace(".", "p")
            sensitivity[
                f"sensitivity_interpolated_cells_max_gap_{label}_nm"
            ] = len(candidate_columns)
    stats = {
        "raw_positive_support_points": sum(len(values) for values in grouped.values()),
        "raw_positive_unique_wavelengths": len(support),
        "raw_support_min_nm": support[0][0] if support else math.nan,
        "raw_support_max_nm": support[-1][0] if support else math.nan,
        "raw_support_span_nm": span,
        "native_observed_grid_cells": int(observed.sum()),
        "interpolated_training_cells": int(interpolated.sum()),
        "training_target_cells": int(training.sum()),
        "maximum_interpolation_bracketing_gap_nm": maximum_used_gap,
        "duplicate_wavelength_groups": duplicate_groups,
        "duplicate_wavelength_replicates": duplicate_replicates,
        "duplicate_wavelength_max_range": duplicate_max_range,
        "rejected_nonpositive_nonfinite_or_out_of_range_points": rejected_values,
        "materialization_origin": "affected_parent_deterministic_recovery_parse",
        **sensitivity,
    }
    return row_values, observed, training, interpolated, stats


def _store_raw_spectrum(
    *,
    values: np.ndarray,
    observed_mask: np.ndarray,
    training_mask: np.ndarray | None,
    interpolated_mask: np.ndarray | None,
    row_index: int,
    points: list[tuple[float, float]],
    recovery_policy: Mapping[str, Any] | None,
    diagnostics: dict[int, dict[str, Any]] | None,
    source_quality_rule_id: str = "not_applicable",
    source_quality_rejected_points: int = 0,
) -> None:
    row_values, observed, training, interpolated, stats = _finalize_raw_spectrum(
        points, recovery_policy
    )
    values[row_index] = row_values
    observed_mask[row_index] = observed
    if training_mask is not None:
        training_mask[row_index] = training
    if interpolated_mask is not None:
        interpolated_mask[row_index] = interpolated
    if diagnostics is not None:
        diagnostics[row_index] = {
            **stats,
            "source_quality_rule_id": str(source_quality_rule_id),
            "source_quality_rejected_points": int(source_quality_rejected_points),
        }


def _csv_rows(payload: bytes) -> tuple[list[str], list[dict[str, str]]]:
    stream = io.StringIO(payload.decode("utf-8-sig"), newline="")
    reader = csv.DictReader(stream)
    if reader.fieldnames is None:
        raise InternalProvisionalModelViewError("CSV target header is absent")
    return list(reader.fieldnames), list(reader)


def _materialize_bco_long(
    *,
    payload: bytes,
    selection: pd.DataFrame,
    values: np.ndarray,
    mask: np.ndarray,
    wavelength_field: str,
    target_field: str,
    training_mask: np.ndarray | None = None,
    interpolated_mask: np.ndarray | None = None,
    recovery_policy: Mapping[str, Any] | None = None,
    diagnostics: dict[int, dict[str, Any]] | None = None,
) -> None:
    fields, rows = _csv_rows(payload)
    if wavelength_field not in fields or target_field not in fields:
        raise InternalProvisionalModelViewError("BCO long target schema drifted")
    pattern = re.compile(r"csv_rows=(\d+):(\d+)$")
    for item in selection.itertuples():
        match = pattern.fullmatch(str(item.source_locator))
        if match is None:
            raise InternalProvisionalModelViewError("BCO long locator drifted")
        start, end = map(int, match.groups())
        points: list[tuple[float, float]] = []
        for line_number in range(start, end + 1):
            row = rows[line_number - 2]
            wavelength = _float(row.get(wavelength_field))
            target = _float(row.get(target_field))
            if wavelength is not None and target is not None:
                points.append((wavelength, target))
        _store_raw_spectrum(
            values=values,
            observed_mask=mask,
            training_mask=training_mask,
            interpolated_mask=interpolated_mask,
            row_index=int(item.materialization_index),
            points=points,
            recovery_policy=recovery_policy,
            diagnostics=diagnostics,
        )


def _materialize_bco_3291(
    *,
    payload: bytes,
    selection: pd.DataFrame,
    values: np.ndarray,
    mask: np.ndarray,
    training_mask: np.ndarray | None = None,
    interpolated_mask: np.ndarray | None = None,
    recovery_policy: Mapping[str, Any] | None = None,
    diagnostics: dict[int, dict[str, Any]] | None = None,
) -> None:
    fields, rows = _csv_rows(payload)
    if "Wavelength" not in fields:
        raise InternalProvisionalModelViewError("BCO 3291 wavelength field drifted")
    pattern = re.compile(r"csv_rows=(\d+):(\d+);column=([^;]+)$")
    for item in selection.itertuples():
        match = pattern.fullmatch(str(item.source_locator))
        if match is None:
            raise InternalProvisionalModelViewError("BCO 3291 locator drifted")
        start, end = map(int, match.groups()[:2])
        target_field = match.group(3)
        if target_field not in fields:
            raise InternalProvisionalModelViewError("BCO 3291 target column drifted")
        points: list[tuple[float, float]] = []
        for line_number in range(start, end + 1):
            row = rows[line_number - 2]
            wavelength = _float(row.get("Wavelength"))
            target = _float(row.get(target_field))
            if wavelength is not None and target is not None:
                points.append((wavelength, target))
        _store_raw_spectrum(
            values=values,
            observed_mask=mask,
            training_mask=training_mask,
            interpolated_mask=interpolated_mask,
            row_index=int(item.materialization_index),
            points=points,
            recovery_policy=recovery_policy,
            diagnostics=diagnostics,
        )


def _materialize_bco_921060(
    *,
    payload: bytes,
    selection: pd.DataFrame,
    values: np.ndarray,
    mask: np.ndarray,
    training_mask: np.ndarray | None = None,
    interpolated_mask: np.ndarray | None = None,
    recovery_policy: Mapping[str, Any] | None = None,
    diagnostics: dict[int, dict[str, Any]] | None = None,
) -> None:
    fields, rows = _csv_rows(payload)
    targets: list[tuple[str, float]] = []
    pattern = re.compile(r"Absorbance_at_wavelength_location_([0-9]+)$")
    for field in fields:
        match = pattern.fullmatch(field)
        if match:
            targets.append((field, float(match.group(1))))
    if len(targets) != 551:
        raise InternalProvisionalModelViewError("BCO 921060 target schema drifted")
    locator_pattern = re.compile(r"csv_row=(\d+)$")
    conversion = math.log(10.0) / 0.01
    for item in selection.itertuples():
        match = locator_pattern.fullmatch(str(item.source_locator))
        if match is None:
            raise InternalProvisionalModelViewError("BCO 921060 locator drifted")
        row = rows[int(match.group(1)) - 2]
        points: list[tuple[float, float]] = []
        for field, wavelength in targets:
            absorbance = _float(row.get(field))
            if absorbance is not None:
                points.append((wavelength, absorbance * conversion))
        _store_raw_spectrum(
            values=values,
            observed_mask=mask,
            training_mask=training_mask,
            interpolated_mask=interpolated_mask,
            row_index=int(item.materialization_index),
            points=points,
            recovery_policy=recovery_policy,
            diagnostics=diagnostics,
        )


def _materialize_bco_921060_napierian_identity(
    *,
    payload: bytes,
    selection: pd.DataFrame,
    values: np.ndarray,
    mask: np.ndarray,
    training_mask: np.ndarray | None = None,
    interpolated_mask: np.ndarray | None = None,
    recovery_policy: Mapping[str, Any] | None = None,
    diagnostics: dict[int, dict[str, Any]] | None = None,
) -> None:
    """Materialize provider-reported 921060 absorption coefficients in m^-1.

    The provider column names retain the historical ``Absorbance`` label, but
    the reviewed dataset documentation defines the values as already converted
    Napierian absorption coefficients.  This adapter deliberately performs no
    path-length or logarithm-base conversion.  The legacy conversion adapter
    above remains available only to reproduce pre-QC authorities.
    """

    fields, rows = _csv_rows(payload)
    targets: list[tuple[str, float]] = []
    pattern = re.compile(r"Absorbance_at_wavelength_location_([0-9]+)$")
    for field in fields:
        match = pattern.fullmatch(field)
        if match:
            targets.append((field, float(match.group(1))))
    if len(targets) != 551:
        raise InternalProvisionalModelViewError("BCO 921060 target schema drifted")
    locator_pattern = re.compile(r"csv_row=(\d+)$")
    for item in selection.itertuples():
        match = locator_pattern.fullmatch(str(item.source_locator))
        if match is None:
            raise InternalProvisionalModelViewError("BCO 921060 locator drifted")
        row = rows[int(match.group(1)) - 2]
        points = [
            (wavelength, coefficient)
            for field, wavelength in targets
            if (coefficient := _float(row.get(field))) is not None
        ]
        _store_raw_spectrum(
            values=values,
            observed_mask=mask,
            training_mask=training_mask,
            interpolated_mask=interpolated_mask,
            row_index=int(item.materialization_index),
            points=points,
            recovery_policy=recovery_policy,
            diagnostics=diagnostics,
        )


def _seabass_delimiter(value: str) -> str | None:
    normalized = value.strip().casefold()
    if normalized in {"comma", ","}:
        return ","
    if normalized in {"tab", "\\t"}:
        return "\t"
    if normalized in {"space", "whitespace"}:
        return None
    raise InternalProvisionalModelViewError("SeaBASS delimiter is unsupported")


def _canonical_quality_flag(value: Any) -> str | None:
    number = _float(value)
    if number is None:
        return None
    if float(number).is_integer():
        return str(int(number))
    return format(float(number), ".15g")


def _seabass_parent_exclusion_rule(
    *,
    payload: bytes,
    header_text: str,
    quality_policy: Mapping[str, Any] | None,
) -> str | None:
    if not isinstance(quality_policy, Mapping):
        return None
    exclusions = quality_policy.get("parent_sha256_exclusions", [])
    if not isinstance(exclusions, list):
        raise InternalProvisionalModelViewError(
            "SeaBASS parent exclusion contract is invalid"
        )
    normalized_header = " ".join(header_text.casefold().split())
    payload_sha256 = hashlib.sha256(payload).hexdigest()
    configured_hashes: set[str] = set()
    match: str | None = None
    for raw_exclusion in exclusions:
        if not isinstance(raw_exclusion, Mapping):
            raise InternalProvisionalModelViewError(
                "SeaBASS parent exclusion entry is invalid"
            )
        source_sha256 = str(raw_exclusion.get("source_sha256") or "").lower()
        rule_id = str(raw_exclusion.get("rule_id") or "")
        phrases = raw_exclusion.get("required_header_phrases")
        if (
            re.fullmatch(r"[0-9a-f]{64}", source_sha256) is None
            or source_sha256 in configured_hashes
            or not rule_id
            or not isinstance(phrases, list)
            or not phrases
        ):
            raise InternalProvisionalModelViewError(
                "SeaBASS parent exclusion entry is incomplete"
            )
        configured_hashes.add(source_sha256)
        if source_sha256 != payload_sha256:
            continue
        normalized_phrases = [
            " ".join(str(value).casefold().split()) for value in phrases
        ]
        if not all(phrase in normalized_header for phrase in normalized_phrases):
            raise InternalProvisionalModelViewError(
                "SeaBASS excluded parent header evidence drifted"
            )
        match = rule_id
    return match


def _seabass_quality_rule(
    *,
    header_text: str,
    lower_fields: list[str],
    quality_policy: Mapping[str, Any] | None,
) -> tuple[str, frozenset[str]]:
    """Resolve a source-declared SeaBASS quality convention without guessing.

    SeaBASS does not impose one universal numeric convention on an arbitrary
    ``quality`` field.  The accepted value therefore has to be bound to an
    exact, file-local explanatory phrase.  An unrecognised convention rejects
    target points rather than interpreting the flag by memory or magnitude.
    """

    if "quality" not in lower_fields:
        return "quality_field_absent", frozenset()
    if not isinstance(quality_policy, Mapping):
        raise InternalProvisionalModelViewError(
            "SeaBASS quality field lacks a frozen quality policy"
        )
    normalized_header = " ".join(header_text.casefold().split())
    rules = quality_policy.get("rules")
    if not isinstance(rules, list) or not rules:
        raise InternalProvisionalModelViewError("SeaBASS quality rules are absent")
    matches: list[tuple[str, frozenset[str]]] = []
    for raw_rule in rules:
        if not isinstance(raw_rule, Mapping):
            raise InternalProvisionalModelViewError("SeaBASS quality rule is invalid")
        rule_id = str(raw_rule.get("rule_id") or "")
        phrases = raw_rule.get("required_header_phrases")
        accepted = raw_rule.get("accepted_flags")
        if (
            not rule_id
            or not isinstance(phrases, list)
            or not phrases
            or not isinstance(accepted, list)
            or not accepted
        ):
            raise InternalProvisionalModelViewError(
                "SeaBASS quality rule contract is incomplete"
            )
        normalized_phrases = [" ".join(str(value).casefold().split()) for value in phrases]
        if all(phrase in normalized_header for phrase in normalized_phrases):
            flags = frozenset(
                flag
                for value in accepted
                if (flag := _canonical_quality_flag(value)) is not None
            )
            if len(flags) != len(accepted):
                raise InternalProvisionalModelViewError(
                    "SeaBASS accepted quality flag is invalid"
                )
            matches.append((rule_id, flags))
    if len(matches) > 1:
        raise InternalProvisionalModelViewError(
            "SeaBASS quality header matches multiple frozen conventions"
        )
    if matches:
        return matches[0]
    if str(quality_policy.get("unrecognized_quality_semantics")) != "reject_all_target_points":
        raise InternalProvisionalModelViewError(
            "SeaBASS unrecognised quality convention lacks fail-closed policy"
        )
    return "unrecognized_quality_semantics_reject_all", frozenset()


def _materialize_seabass(
    *,
    payload: bytes,
    selection: pd.DataFrame,
    values: np.ndarray,
    mask: np.ndarray,
    training_mask: np.ndarray | None = None,
    interpolated_mask: np.ndarray | None = None,
    recovery_policy: Mapping[str, Any] | None = None,
    diagnostics: dict[int, dict[str, Any]] | None = None,
    quality_policy: Mapping[str, Any] | None = None,
) -> None:
    binary = io.BytesIO(payload)
    header, header_bytes = parse_seabass_header(binary)
    fields = [part.strip() for part in header.get("fields", "").split(",") if part.strip()]
    units_text = header.get("units", "")
    units = [part.strip() for part in units_text.split(",")] if units_text else []
    if not fields or len(units) != len(fields):
        raise InternalProvisionalModelViewError("eligible SeaBASS fields/units drifted")
    delimiter = _seabass_delimiter(header.get("delimiter", "comma"))
    text = io.TextIOWrapper(binary, encoding="utf-8", newline="")
    try:
        data_rows = (
            [line.split() for line in text if line.strip()]
            if delimiter is None
            else [row for row in csv.reader(text, delimiter=delimiter) if row]
        )
    finally:
        text.detach()
    lower = [field.casefold() for field in fields]
    header_text = payload[:header_bytes].decode("utf-8", errors="replace")
    parent_exclusion_rule_id = _seabass_parent_exclusion_rule(
        payload=payload,
        header_text=header_text,
        quality_policy=quality_policy,
    )
    quality_index = lower.index("quality") if "quality" in lower else None
    quality_rule_id, accepted_quality_flags = _seabass_quality_rule(
        header_text=header_text,
        lower_fields=lower,
        quality_policy=quality_policy,
    )
    if parent_exclusion_rule_id is not None:
        quality_rule_id = parent_exclusion_rule_id

    def quality_is_accepted(raw: list[str]) -> bool:
        if parent_exclusion_rule_id is not None:
            return False
        if quality_index is None:
            return True
        flag = _canonical_quality_flag(raw[quality_index])
        return flag is not None and flag in accepted_quality_flags

    long_index = lower.index("ag") if "ag" in lower else None
    wavelength_index = lower.index("wavelength") if "wavelength" in lower else None
    wide = [
        (index, float(match.group(1)))
        for index, field in enumerate(lower)
        if (match := re.fullmatch(r"ag([0-9]+(?:\.[0-9]+)?)", field))
    ]
    target_indexes = [long_index] if long_index is not None else [index for index, _ in wide]
    if (
        not target_indexes
        or any(index is None for index in target_indexes)
        or any(
            units[int(index)].casefold().replace(" ", "")
            not in ACCEPTED_M_INVERSE_UNITS
            for index in target_indexes
        )
    ):
        raise InternalProvisionalModelViewError(
            "eligible SeaBASS target identity or unit drifted"
        )
    expected_prefix = f"header_end_byte={header_bytes};"
    if not selection["source_locator"].astype(str).str.startswith(expected_prefix).all():
        raise InternalProvisionalModelViewError("SeaBASS header locator drifted")
    if long_index is not None:
        if wavelength_index is None or selection.empty:
            raise InternalProvisionalModelViewError("SeaBASS long target contract drifted")

        locator_pattern = re.compile(
            r"header_end_byte=(\d+);data_rows=(\d+):(\d+)"
            r"(?:;row_identity_sha256=([0-9a-f]{64}))?$"
        )
        legacy_selection: tuple[int, int, int] | None = None
        grouped_selection: dict[str, tuple[int, int, int]] = {}
        for item in selection.itertuples():
            match = locator_pattern.fullmatch(str(item.source_locator))
            if match is None or int(match.group(1)) != header_bytes:
                raise InternalProvisionalModelViewError("SeaBASS long locator drifted")
            first = int(match.group(2))
            last = int(match.group(3))
            if not 1 <= first <= last <= len(data_rows):
                raise InternalProvisionalModelViewError(
                    "SeaBASS long locator row range drifted"
                )
            output_index = int(item.materialization_index)
            identity_sha256 = match.group(4)
            if identity_sha256 is None:
                if legacy_selection is not None or grouped_selection:
                    raise InternalProvisionalModelViewError(
                        "SeaBASS long locator modes are mixed or duplicated"
                    )
                legacy_selection = (output_index, first, last)
            else:
                if legacy_selection is not None or identity_sha256 in grouped_selection:
                    raise InternalProvisionalModelViewError(
                        "SeaBASS long locator modes are mixed or duplicated"
                    )
                grouped_selection[identity_sha256] = (output_index, first, last)

        points_by_output: dict[int, list[tuple[float, float]]] = defaultdict(list)
        rejected_by_output: Counter[int] = Counter()
        observed_rows_by_identity: dict[str, list[int]] = defaultdict(list)
        identity_indexes = [
            index
            for index, field in enumerate(lower)
            if field in SEABASS_LONG_OBSERVATION_FIELDS
        ]
        if grouped_selection and not identity_indexes:
            raise InternalProvisionalModelViewError(
                "SeaBASS long grouped locator lacks observation identity fields"
            )

        for data_index, raw in enumerate(data_rows, start=1):
            if len(raw) > len(fields) and all(not value.strip() for value in raw[len(fields) :]):
                raw = raw[: len(fields)]
            if len(raw) != len(fields):
                continue
            output_index: int | None = None
            if legacy_selection is not None:
                legacy_output, first, last = legacy_selection
                if first <= data_index <= last:
                    output_index = legacy_output
            else:
                identity_payload = {
                    fields[index]: str(raw[index]).strip()
                    for index in identity_indexes
                }
                identity_sha256 = hashlib.sha256(
                    json.dumps(
                        identity_payload,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
                selected = grouped_selection.get(identity_sha256)
                if selected is not None:
                    output_index = selected[0]
                    observed_rows_by_identity[identity_sha256].append(data_index)
            if output_index is None:
                continue
            wavelength = _float(raw[wavelength_index])
            target = _float(raw[long_index])
            if wavelength is not None and target is not None:
                points_by_output.setdefault(output_index, [])
                if quality_is_accepted(raw):
                    points_by_output[output_index].append((wavelength, target))
                else:
                    rejected_by_output[output_index] += 1

        if grouped_selection:
            for identity_sha256, (_, first, last) in grouped_selection.items():
                observed_rows = observed_rows_by_identity.get(identity_sha256, [])
                if not observed_rows or observed_rows[0] != first or observed_rows[-1] != last:
                    raise InternalProvisionalModelViewError(
                        "SeaBASS long row-identity locator drifted"
                    )
        expected_outputs = (
            {legacy_selection[0]} if legacy_selection is not None else {
                item[0] for item in grouped_selection.values()
            }
        )
        if set(points_by_output) != expected_outputs:
            raise InternalProvisionalModelViewError(
                "SeaBASS long selected observation has no materializable target"
            )
        for output_index, points in points_by_output.items():
            _store_raw_spectrum(
                values=values,
                observed_mask=mask,
                training_mask=training_mask,
                interpolated_mask=interpolated_mask,
                row_index=output_index,
                points=points,
                recovery_policy=recovery_policy,
                diagnostics=diagnostics,
                source_quality_rule_id=quality_rule_id,
                source_quality_rejected_points=int(rejected_by_output[output_index]),
            )
        return
    by_data_row: dict[int, int] = {}
    pattern = re.compile(r"header_end_byte=\d+;data_row=(\d+)$")
    for item in selection.itertuples():
        match = pattern.fullmatch(str(item.source_locator))
        if match is None:
            raise InternalProvisionalModelViewError("SeaBASS wide locator drifted")
        by_data_row[int(match.group(1))] = int(item.materialization_index)
    if len(by_data_row) != len(selection):
        raise InternalProvisionalModelViewError(
            "SeaBASS wide target locators are duplicated"
        )
    for data_index, raw in enumerate(data_rows, start=1):
        output_index = by_data_row.get(data_index)
        if output_index is None:
            continue
        if len(raw) > len(fields) and all(not value.strip() for value in raw[len(fields) :]):
            raw = raw[: len(fields)]
        if len(raw) != len(fields):
            continue
        points: list[tuple[float, float]] = []
        for index, wavelength in wide:
            target = _float(raw[index])
            if target is not None:
                points.append((wavelength, target))
        rejected_points = 0
        if not quality_is_accepted(raw):
            rejected_points = len(points)
            points = []
        _store_raw_spectrum(
            values=values,
            observed_mask=mask,
            training_mask=training_mask,
            interpolated_mask=interpolated_mask,
            row_index=output_index,
            points=points,
            recovery_policy=recovery_policy,
            diagnostics=diagnostics,
            source_quality_rule_id=quality_rule_id,
            source_quality_rejected_points=rejected_points,
        )


def _materialize_clivar_workbook(
    *,
    payload: bytes,
    selection: pd.DataFrame,
    values: np.ndarray,
    mask: np.ndarray,
    sheet_name: str,
    expected_header_sha256: str,
    training_mask: np.ndarray | None = None,
    interpolated_mask: np.ndarray | None = None,
    recovery_policy: Mapping[str, Any] | None = None,
    diagnostics: dict[int, dict[str, Any]] | None = None,
) -> None:
    """Materialize selected private CLIVAR rows as identity-transformed ag."""

    locator_pattern = re.compile(rf"{re.escape(sheet_name)}!(\d+)$")
    row_to_output: dict[int, int] = {}
    for item in selection.itertuples():
        match = locator_pattern.fullmatch(str(item.source_locator))
        if match is None:
            raise InternalProvisionalModelViewError("CLIVAR workbook locator drifted")
        excel_row = int(match.group(1))
        if excel_row in row_to_output:
            raise InternalProvisionalModelViewError(
                "CLIVAR workbook locators are duplicated"
            )
        row_to_output[excel_row] = int(item.materialization_index)

    workbook = load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
    try:
        if sheet_name not in workbook.sheetnames:
            raise InternalProvisionalModelViewError("CLIVAR workbook sheet drifted")
        rows = workbook[sheet_name].iter_rows(values_only=True)
        headers = list(next(rows))
        normalized_headers = []
        for value in headers:
            if value is None:
                normalized_headers.append("")
            elif isinstance(value, (int, float)) and float(value).is_integer():
                normalized_headers.append(str(int(value)))
            else:
                normalized_headers.append(str(value).strip())
        if json_sha(normalized_headers) != expected_header_sha256:
            raise InternalProvisionalModelViewError("CLIVAR workbook header drifted")
        wavelength_columns = [
            (index, int(value))
            for index, value in enumerate(headers)
            if isinstance(value, (int, float))
            and float(value).is_integer()
            and 275 <= int(value) <= 500
        ]
        if [wavelength for _, wavelength in wavelength_columns] != list(
            range(275, 501)
        ):
            raise InternalProvisionalModelViewError(
                "CLIVAR target wavelength block drifted"
            )
        unresolved = set(row_to_output)
        for excel_row, raw in enumerate(rows, start=2):
            output_index = row_to_output.get(excel_row)
            if output_index is None:
                continue
            points = []
            for column, wavelength in wavelength_columns:
                target = _float(raw[column])
                if target is not None:
                    points.append((float(wavelength), target))
            _store_raw_spectrum(
                values=values,
                observed_mask=mask,
                training_mask=training_mask,
                interpolated_mask=interpolated_mask,
                row_index=output_index,
                points=points,
                recovery_policy=recovery_policy,
                diagnostics=diagnostics,
            )
            unresolved.remove(excel_row)
        if unresolved:
            raise InternalProvisionalModelViewError(
                "CLIVAR selection references absent workbook rows"
            )
    finally:
        workbook.close()


def _season_features(datetime_values: pd.Series) -> dict[str, np.ndarray]:
    parsed = pd.to_datetime(datetime_values, errors="coerce", utc=True)
    day = parsed.dt.dayofyear.to_numpy(dtype=float)
    phase = 2.0 * np.pi * (day - 1.0) / 365.2425
    valid = np.isfinite(day)
    out: dict[str, np.ndarray] = {}
    for harmonic in (1, 2, 3):
        sin = np.full(len(day), np.nan, dtype=np.float32)
        cos = np.full(len(day), np.nan, dtype=np.float32)
        sin[valid] = np.sin(harmonic * phase[valid]).astype(np.float32)
        cos[valid] = np.cos(harmonic * phase[valid]).astype(np.float32)
        suffix = "" if harmonic == 1 else str(harmonic)
        out[f"season{suffix}_sin"] = sin
        out[f"season{suffix}_cos"] = cos
    return out


def _sanitize_depth_values(
    values: pd.Series, policy: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the frozen missing-sentinel and near-surface depth policy."""

    depth = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    actions = np.full(len(depth), "retained", dtype=object)
    actions[~np.isfinite(depth)] = "missing"
    sentinels = tuple(float(value) for value in policy["missing_sentinels_m"])
    sentinel_mask = np.zeros(len(depth), dtype=bool)
    for sentinel in sentinels:
        sentinel_mask |= np.isfinite(depth) & (depth == sentinel)
    depth[sentinel_mask] = np.nan
    actions[sentinel_mask] = "sentinel_to_missing"
    clamp_min = float(policy["near_surface_clamp_min_m"])
    clamp_max = float(policy["near_surface_clamp_max_m_exclusive"])
    if (
        not clamp_min < 0
        or clamp_max != 0.0
        or policy.get("other_negative_policy") != "fail_closed"
    ):
        raise InternalProvisionalModelViewError("depth QC policy was weakened")
    clamp = np.isfinite(depth) & (depth >= clamp_min) & (depth < clamp_max)
    depth[clamp] = 0.0
    actions[clamp] = "near_surface_clamped_to_zero"
    if np.any(np.isfinite(depth) & (depth < 0.0)):
        raise InternalProvisionalModelViewError(
            "depth is negative outside the frozen near-surface tolerance"
        )
    return depth, actions.astype(str)


def _samples(selection: pd.DataFrame, config: Mapping[str, Any]) -> pd.DataFrame:
    depth, depth_actions = _sanitize_depth_values(
        selection["depth_m"], config["depth_qc"]
    )
    samples = pd.DataFrame(
        {
            "sample_id": selection["record_id"].astype(str),
            "record_id": selection["record_id"].astype(str),
            "source": selection["source_id"].astype(str),
            "source_group": selection["source_id"].astype(str),
            "source_file": selection["source_relative_path"].astype(str),
            "dataset_id": selection["source_id"].astype(str),
            "datetime_utc": selection["datetime"].astype(str),
            "latitude": pd.to_numeric(selection["latitude"], errors="coerce"),
            "longitude": pd.to_numeric(selection["longitude"], errors="coerce"),
            "depth_m": depth,
            "depth_qc_action": depth_actions,
            "candidate_leakage_component_id": selection[
                "candidate_leakage_component_id"
            ].astype(str),
            "duplicate_component_id": selection["duplicate_component_id"].astype(str),
            "exact_spectrum_fingerprint": selection[
                "exact_spectrum_fingerprint"
            ].astype(str),
            "normalized_spectrum_identity": selection[
                "normalized_spectrum_identity"
            ].astype(str),
            "exact_spectrum_multiplicity": selection[
                "exact_spectrum_multiplicity"
            ].astype("int64"),
            "sample_group_id": selection["sample_group_id"].astype(str),
            "sample_group_weight": selection["sample_group_weight"].astype(float),
            "quotient_leakage_component_id": selection[
                "quotient_leakage_component_id"
            ].astype(str),
            "same_sample_distinct_spectrum": selection[
                "same_sample_distinct_spectrum"
            ].astype(bool),
            "near_overlap_grouped": selection["near_overlap_grouped"].astype(bool),
            "permanent_e16_exclusion": selection["permanent_e16_exclusion"].astype(bool),
            "permission_pending": selection["permission_pending"].astype(bool),
            "redistribution_pending": selection["redistribution_pending"].astype(bool),
            "publication_pending": selection["publication_pending"].astype(bool),
            "release_tier": selection["release_tier"].astype(str),
        }
    )
    for name, values in _season_features(samples["datetime_utc"]).items():
        samples[name] = values
    log_depth = np.full(len(depth), np.nan, dtype=np.float32)
    nonnegative_depth = np.isfinite(depth) & (depth >= 0)
    log_depth[nonnegative_depth] = np.log1p(depth[nonnegative_depth]).astype(
        np.float32
    )
    samples["log1p_depth"] = log_depth
    disabled_dynamic = set(map(str, config["covariates"]["disabled_dynamic_features"]))
    disabled_static = set(map(str, config["covariates"]["disabled_static_features"]))
    if disabled_dynamic | set(config["covariates"]["active_dynamic_features"]) != set(
        DEFAULT_DYNAMIC_FEATURES
    ) or disabled_dynamic & set(config["covariates"]["active_dynamic_features"]):
        raise InternalProvisionalModelViewError("dynamic feature policy is not exhaustive")
    if disabled_static != set(DEFAULT_STATIC_FEATURES):
        raise InternalProvisionalModelViewError("static feature policy is not exhaustive")
    for name in DEFAULT_DYNAMIC_FEATURES:
        if name not in samples:
            samples[name] = np.float32(0.0) if name in disabled_dynamic else np.nan
    for name in DEFAULT_STATIC_FEATURES:
        samples[name] = np.float32(0.0)
    return samples


def _balanced_component_split(
    samples: pd.DataFrame,
    observed_counts: np.ndarray,
    training_counts: np.ndarray,
    split_config: Mapping[str, Any],
) -> tuple[pd.Series, pd.DataFrame]:
    """Assign indivisible quotient components with deterministic multi-objective balance."""

    roles = tuple(map(str, split_config["required_roles"]))
    fractions = {
        str(role): float(value)
        for role, value in split_config["target_fractions"].items()
    }
    if set(roles) != set(fractions) or abs(sum(fractions.values()) - 1.0) > 1.0e-12:
        raise InternalProvisionalModelViewError("split target fractions are invalid")
    if any(value <= 0.0 for value in fractions.values()):
        raise InternalProvisionalModelViewError("split target fractions must be positive")
    if len(samples) != len(observed_counts) or len(samples) != len(training_counts):
        raise InternalProvisionalModelViewError("split target-cell inputs are misaligned")
    required = {
        "quotient_leakage_component_id",
        "sample_group_id",
        "sample_group_weight",
        "source",
    }
    if missing := sorted(required - set(samples.columns)):
        raise InternalProvisionalModelViewError(f"split fields absent: {missing}")
    component_ids = samples["quotient_leakage_component_id"].astype(str)
    sample_group_ids = samples["sample_group_id"].astype(str)
    if component_ids.eq("").any() or sample_group_ids.eq("").any():
        raise InternalProvisionalModelViewError("split grouping identifiers are empty")
    weights = pd.to_numeric(samples["sample_group_weight"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.all(np.isfinite(weights) & (weights > 0.0)):
        raise InternalProvisionalModelViewError("sample-group weights are invalid")
    weight_sums = pd.Series(weights).groupby(sample_group_ids.reset_index(drop=True)).sum()
    tolerance = float(split_config.get("sample_group_weight_sum_tolerance", 1.0e-9))
    if not np.allclose(weight_sums.to_numpy(), 1.0, rtol=0.0, atol=tolerance):
        raise InternalProvisionalModelViewError("sample-group weights do not sum to one")
    group_component_counts = pd.DataFrame(
        {"group": sample_group_ids, "component": component_ids}
    ).groupby("group")["component"].nunique()
    if not bool((group_component_counts == 1).all()):
        raise InternalProvisionalModelViewError(
            "sample group crosses quotient leakage components"
        )

    frame = pd.DataFrame(
        {
            "component": component_ids,
            "source": samples["source"].astype(str),
            "representatives": 1.0,
            "observed_cells": np.asarray(observed_counts, dtype=float),
            "training_cells": np.asarray(training_counts, dtype=float),
            "sample_group_weight": weights,
        }
    )
    component = frame.groupby("component", sort=True).agg(
        representatives=("representatives", "sum"),
        observed_cells=("observed_cells", "sum"),
        training_cells=("training_cells", "sum"),
        sample_group_weight=("sample_group_weight", "sum"),
    )
    source_weight = frame.pivot_table(
        index="component",
        columns="source",
        values="sample_group_weight",
        aggfunc="sum",
        fill_value=0.0,
    ).reindex(component.index, fill_value=0.0)
    source_cells = frame.pivot_table(
        index="component",
        columns="source",
        values="observed_cells",
        aggfunc="sum",
        fill_value=0.0,
    ).reindex(component.index, fill_value=0.0)
    metric_weights = {
        "representatives": 1.0,
        "observed_cells": 3.0,
        "training_cells": 3.0,
        "sample_group_weight": 2.0,
    }
    metric_names = tuple(metric_weights)
    metric_weight_array = np.asarray(
        [metric_weights[name] for name in metric_names], dtype=float
    )
    total_metrics = component[list(metric_names)].sum(axis=0).to_numpy(dtype=float)
    target_metrics = np.asarray(
        [total_metrics * fractions[role] for role in roles], dtype=float
    )
    metric_scales = np.maximum(target_metrics, 1.0)
    assigned_metrics = np.zeros_like(target_metrics)
    source_weight_totals = source_weight.sum(axis=0).to_numpy(dtype=float)
    source_cell_totals = source_cells.sum(axis=0).to_numpy(dtype=float)
    target_source_weight = np.asarray(
        [source_weight_totals * fractions[role] for role in roles], dtype=float
    )
    target_source_cells = np.asarray(
        [source_cell_totals * fractions[role] for role in roles], dtype=float
    )
    source_weight_scales = np.maximum(target_source_weight, 1.0)
    source_cell_scales = np.maximum(target_source_cells, 1.0)
    assigned_source_weight = np.zeros_like(target_source_weight)
    assigned_source_cells = np.zeros_like(target_source_cells)
    assignment: dict[str, str] = {}
    ordered_components = component.sort_values(
        ["training_cells", "observed_cells", "sample_group_weight", "representatives"],
        ascending=[False, False, False, False],
        kind="mergesort",
    ).index.tolist()

    ordered_metric_values = component.loc[ordered_components, list(metric_names)].to_numpy(
        dtype=float
    )
    ordered_source_weight = source_weight.loc[ordered_components].to_numpy(dtype=float)
    ordered_source_cells = source_cells.loc[ordered_components].to_numpy(dtype=float)
    for component_id in ordered_components:
        index = len(assignment)
        metric_values = ordered_metric_values[index]
        source_weight_values = ordered_source_weight[index]
        source_cell_values = ordered_source_cells[index]
        role_scores: list[float] = []
        for role_index in range(len(roles)):
            metric_state = assigned_metrics.copy()
            source_weight_state = assigned_source_weight.copy()
            source_cell_state = assigned_source_cells.copy()
            metric_state[role_index] += metric_values
            source_weight_state[role_index] += source_weight_values
            source_cell_state[role_index] += source_cell_values
            role_scores.append(
                float(
                    (
                        np.square((metric_state - target_metrics) / metric_scales)
                        * metric_weight_array.reshape(1, -1)
                    ).sum()
                    + np.square(
                        (source_weight_state - target_source_weight)
                        / source_weight_scales
                    ).sum()
                    + np.square(
                        (source_cell_state - target_source_cells) / source_cell_scales
                    ).sum()
                )
            )
        chosen_index = min(range(len(roles)), key=lambda index: (role_scores[index], index))
        chosen = roles[chosen_index]
        assignment[str(component_id)] = chosen
        assigned_metrics[chosen_index] += metric_values
        assigned_source_weight[chosen_index] += source_weight_values
        assigned_source_cells[chosen_index] += source_cell_values
    if set(assignment.values()) != set(roles):
        raise InternalProvisionalModelViewError("balanced split produced an empty role")
    row_roles = component_ids.map(assignment)
    if row_roles.isna().any():
        raise InternalProvisionalModelViewError("balanced split missed a quotient component")
    component_table = component.reset_index()
    component_table["internal_provisional_split"] = component_table["component"].map(
        assignment
    )
    component_table = component_table.rename(
        columns={"component": "quotient_leakage_component_id"}
    )
    return row_roles.astype(str), component_table


def _artifact_record(path: Path, row_count: int, fields: list[str]) -> dict[str, Any]:
    return {
        "path": path.name,
        "sha256": sha256_path(path),
        "bytes": path.stat().st_size,
        "format": "parquet",
        "row_count": row_count,
        "schema_fields": fields,
        "schema_sha256": json_sha(fields),
        "storage_class": "ignored_local_authority",
    }


def _inherit_baseline_diagnostics(
    baseline_decisions: pd.DataFrame,
    baseline_ids: list[str],
    baseline_positions: np.ndarray,
    observed_counts: np.ndarray,
    interpolated_counts: np.ndarray,
    training_counts: np.ndarray,
) -> dict[int, dict[str, Any]]:
    if (
        "record_id" not in baseline_decisions
        or baseline_decisions["record_id"].astype(str).duplicated().any()
        or not set(baseline_ids).issubset(
            set(baseline_decisions["record_id"].astype(str))
        )
    ):
        raise InternalProvisionalModelViewError(
            "baseline materialization decisions drifted"
        )
    baseline_diagnostics = baseline_decisions.set_index(
        baseline_decisions["record_id"].astype(str)
    )
    excluded = {
        "record_id",
        "source_id",
        "native_observed_grid_cells",
        "interpolated_training_cells",
        "training_target_cells",
        "materialization_status",
        "deterministic_exclusion_switch",
    }
    diagnostic_columns = [
        column for column in baseline_decisions.columns if column not in excluded
    ]
    diagnostics: dict[int, dict[str, Any]] = {}
    for record_id, position, observed_cells, interpolated_cells, training_cells in zip(
        baseline_ids,
        baseline_positions,
        observed_counts,
        interpolated_counts,
        training_counts,
        strict=True,
    ):
        inherited = baseline_diagnostics.loc[record_id, diagnostic_columns].to_dict()
        diagnostics[int(position)] = {
            **inherited,
            "native_observed_grid_cells": int(observed_cells),
            "interpolated_training_cells": int(interpolated_cells),
            "training_target_cells": int(training_cells),
            "materialization_origin": (
                "reused_hash_verified_baseline:"
                + str(inherited.get("materialization_origin", "unknown"))
            ),
        }
    return diagnostics


def _validate_baseline_target_arrays(
    values: np.ndarray,
    observed_mask: np.ndarray,
    training_mask: np.ndarray,
    interpolated_mask: np.ndarray,
) -> None:
    if not (
        values.shape
        == observed_mask.shape
        == training_mask.shape
        == interpolated_mask.shape
    ):
        raise InternalProvisionalModelViewError("baseline target arrays are misaligned")
    if not np.array_equal(training_mask, observed_mask | interpolated_mask) or np.any(
        observed_mask & interpolated_mask
    ):
        raise InternalProvisionalModelViewError("baseline three-mask invariant failed")
    if not np.all(
        (~training_mask) | (np.isfinite(values) & (values > 0.0))
    ):
        raise InternalProvisionalModelViewError("baseline target value invariant failed")


def _validate_baseline_decision_subset(
    baseline_decision_ids: set[str], selected_ids: set[str]
) -> None:
    """Allow incremental successors while rejecting any missing baseline decision."""

    if not baseline_decision_ids.issubset(selected_ids):
        raise InternalProvisionalModelViewError(
            "baseline decision record set is not contained in successor selection"
        )


def _baseline_cache_invalidation_ids(
    selection: pd.DataFrame,
    baseline_ids: list[str],
    invalidation: Mapping[str, Any] | None,
) -> set[str]:
    if invalidation is None:
        return set()
    source_ids = invalidation.get("source_ids")
    expected_by_source = invalidation.get("expected_records_by_source")
    if (
        not isinstance(source_ids, list)
        or not source_ids
        or not isinstance(expected_by_source, Mapping)
        or set(map(str, source_ids)) != set(map(str, expected_by_source))
    ):
        raise InternalProvisionalModelViewError(
            "baseline cache invalidation source contract is invalid"
        )
    baseline_set = set(map(str, baseline_ids))
    selected = selection.loc[
        selection["source_id"].astype(str).isin(set(map(str, source_ids)))
        & selection["record_id"].astype(str).isin(baseline_set)
    ].copy()
    counts = Counter(selected["source_id"].astype(str))
    expected_counts = {str(key): int(value) for key, value in expected_by_source.items()}
    if dict(sorted(counts.items())) != dict(sorted(expected_counts.items())):
        raise InternalProvisionalModelViewError(
            "baseline cache invalidation source counts drifted"
        )
    invalidated = sorted(selected["record_id"].astype(str))
    parents = sorted(selected["source_relative_path"].astype(str).unique())
    if (
        len(invalidated) != int(invalidation.get("expected_records", -1))
        or json_sha({"record_ids": invalidated})
        != str(invalidation.get("record_ids_sha256") or "")
        or len(parents) != int(invalidation.get("expected_parent_files", -1))
        or json_sha({"relative_paths": parents})
        != str(invalidation.get("parent_paths_sha256") or "")
    ):
        raise InternalProvisionalModelViewError(
            "baseline cache invalidation identity drifted"
        )
    return set(invalidated)


def _overlay_supplemental_diagnostics(
    baseline_decisions: pd.DataFrame,
    supplemental_decisions: pd.DataFrame,
    baseline_ids: list[str],
    observed_counts: np.ndarray,
    interpolated_counts: np.ndarray,
    training_counts: np.ndarray,
    expected_records: int,
) -> pd.DataFrame:
    """Restore hash-bound diagnostics without replacing cached target arrays."""

    baseline = baseline_decisions.copy()
    supplemental = supplemental_decisions.copy()
    required = {
        "record_id",
        "source_id",
        "native_observed_grid_cells",
        "interpolated_training_cells",
        "training_target_cells",
        "materialization_status",
        "deterministic_exclusion_switch",
    }
    if (
        not required.issubset(baseline.columns)
        or not required.issubset(supplemental.columns)
        or baseline["record_id"].astype(str).duplicated().any()
        or supplemental["record_id"].astype(str).duplicated().any()
        or len(supplemental) != expected_records
    ):
        raise InternalProvisionalModelViewError(
            "supplemental baseline diagnostics are invalid"
        )
    baseline["record_id"] = baseline["record_id"].astype(str)
    supplemental["record_id"] = supplemental["record_id"].astype(str)
    baseline_index = baseline.set_index("record_id", drop=False)
    supplemental_index = supplemental.set_index("record_id", drop=False)
    supplemental_ids = supplemental["record_id"].tolist()
    if not set(supplemental_ids).issubset(set(baseline_ids)):
        raise InternalProvisionalModelViewError(
            "supplemental diagnostic record is absent from target cache"
        )
    cached_position = pd.Series(
        np.arange(len(baseline_ids), dtype=np.int64), index=baseline_ids
    )
    positions = cached_position.loc[supplemental_ids].to_numpy(dtype=np.int64)
    expected_core = {
        "native_observed_grid_cells": observed_counts[positions],
        "interpolated_training_cells": interpolated_counts[positions],
        "training_target_cells": training_counts[positions],
    }
    for column, values in expected_core.items():
        supplemental_values = pd.to_numeric(
            supplemental_index.loc[supplemental_ids, column], errors="raise"
        ).to_numpy(dtype=np.int64)
        if not np.array_equal(supplemental_values, values):
            raise InternalProvisionalModelViewError(
                f"supplemental diagnostic target counts drifted: {column}"
            )
    for column in (
        "source_id",
        "materialization_status",
        "deterministic_exclusion_switch",
    ):
        if not np.array_equal(
            supplemental_index.loc[supplemental_ids, column].astype(str).to_numpy(),
            baseline_index.loc[supplemental_ids, column].astype(str).to_numpy(),
        ):
            raise InternalProvisionalModelViewError(
                f"supplemental diagnostic disposition drifted: {column}"
            )
    protected = required
    diagnostic_columns = [
        column for column in supplemental.columns if column not in protected
    ]
    if not set(diagnostic_columns).issubset(baseline.columns):
        raise InternalProvisionalModelViewError(
            "supplemental diagnostic schema differs from target cache"
        )
    baseline_index.loc[supplemental_ids, diagnostic_columns] = (
        supplemental_index.loc[supplemental_ids, diagnostic_columns].to_numpy()
    )
    return baseline_index.loc[baseline["record_id"].tolist()].reset_index(drop=True)


def run_internal_provisional_model_view(
    *,
    config_path: Path,
    eligibility_root: Path,
    baseline_model_view_root: Path,
    baseline_diagnostics_root: Path,
    raw_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    config = _load_yaml(config_path)
    manifest_path = eligibility_root / str(config["eligibility_authority"]["manifest"])
    parent_manifest = _verify_manifest(
        manifest_path, str(config["eligibility_authority"]["manifest_sha256"])
    )
    eligibility_path = _artifact(
        eligibility_root,
        parent_manifest,
        str(config["eligibility_authority"]["representatives_artifact"]),
    )
    baseline_config = config.get("baseline_model_view")
    if not isinstance(baseline_config, Mapping):
        raise InternalProvisionalModelViewError("baseline model-view binding is absent")
    baseline_manifest_path = baseline_model_view_root / str(
        baseline_config["manifest"]
    )
    baseline_manifest = _verify_manifest(
        baseline_manifest_path,
        str(baseline_config["manifest_sha256"]),
    )
    baseline_samples_path = _artifact(
        baseline_model_view_root, baseline_manifest, "samples"
    )
    baseline_values_path = _artifact(
        baseline_model_view_root, baseline_manifest, "values"
    )
    baseline_mask_path = _artifact(
        baseline_model_view_root, baseline_manifest, "observed_mask"
    )
    baseline_training_mask_path = _artifact(
        baseline_model_view_root, baseline_manifest, "training_mask"
    )
    baseline_interpolated_mask_path = _artifact(
        baseline_model_view_root, baseline_manifest, "interpolated_mask"
    )
    baseline_decisions_path = _artifact(
        baseline_model_view_root, baseline_manifest, "materialization_decisions"
    )
    diagnostics_config = config.get("baseline_diagnostics_model_view")
    if not isinstance(diagnostics_config, Mapping):
        raise InternalProvisionalModelViewError(
            "baseline diagnostics model-view binding is absent"
        )
    diagnostics_manifest_path = baseline_diagnostics_root / str(
        diagnostics_config["manifest"]
    )
    diagnostics_manifest = _verify_manifest(
        diagnostics_manifest_path,
        str(diagnostics_config["manifest_sha256"]),
    )
    diagnostics_decisions_path = _artifact(
        baseline_diagnostics_root,
        diagnostics_manifest,
        "materialization_decisions",
    )
    columns = [
        "record_id",
        "source_id",
        "source_relative_path",
        "source_sha256",
        "source_locator",
        "datetime",
        "latitude",
        "longitude",
        "depth_m",
        "candidate_leakage_component_id",
        "duplicate_component_id",
        "exact_spectrum_fingerprint",
        "normalized_spectrum_identity",
        "exact_spectrum_multiplicity",
        "sample_group_id",
        "sample_group_weight",
        "quotient_leakage_component_id",
        "same_sample_distinct_spectrum",
        "near_overlap_grouped",
        "permanent_e16_exclusion",
        "permission_pending",
        "redistribution_pending",
        "publication_pending",
        "release_tier",
    ]
    selection = pq.read_table(eligibility_path, columns=columns).to_pandas()
    expected = int(config["expected"]["quotient_representatives"])
    if len(selection) != expected or selection["record_id"].duplicated().any():
        raise InternalProvisionalModelViewError("eligible parent record set drifted")
    selection["materialization_index"] = np.arange(len(selection), dtype=np.int64)
    values = np.full((len(selection), len(TARGET_COLUMNS)), np.nan, dtype=np.float32)
    mask = np.zeros(values.shape, dtype=bool)
    training_mask = np.zeros(values.shape, dtype=bool)
    interpolated_mask = np.zeros(values.shape, dtype=bool)
    diagnostics: dict[int, dict[str, Any]] = {}
    baseline_samples = pd.read_parquet(
        baseline_samples_path, columns=["sample_id"]
    )
    baseline_values = pd.read_parquet(baseline_values_path)
    baseline_mask = pd.read_parquet(baseline_mask_path)
    baseline_training_mask = pd.read_parquet(baseline_training_mask_path)
    baseline_interpolated_mask = pd.read_parquet(baseline_interpolated_mask_path)
    baseline_decisions = pd.read_parquet(baseline_decisions_path)
    supplemental_decisions = pd.read_parquet(diagnostics_decisions_path)
    baseline_ids = baseline_samples["sample_id"].astype(str).tolist()
    if len(baseline_ids) != int(config["expected"]["cached_records"]):
        raise InternalProvisionalModelViewError("baseline cache record count drifted")
    if (
        baseline_values["sample_id"].astype(str).tolist() != baseline_ids
        or baseline_mask["sample_id"].astype(str).tolist() != baseline_ids
        or baseline_training_mask["sample_id"].astype(str).tolist() != baseline_ids
        or baseline_interpolated_mask["sample_id"].astype(str).tolist() != baseline_ids
        or len(set(baseline_ids)) != len(baseline_ids)
    ):
        raise InternalProvisionalModelViewError("baseline artifact ID order drifted")
    if baseline_manifest.get("target_policy") != config.get("target_policy"):
        raise InternalProvisionalModelViewError(
            "baseline target policy differs from successor target policy"
        )
    selected_index = pd.Series(
        selection["materialization_index"].to_numpy(),
        index=selection["record_id"].astype(str),
    )
    selected_ids = set(selected_index.index)
    removed_baseline_ids = sorted(set(baseline_ids) - selected_ids)
    transition = config.get("baseline_lineage_transition")
    if removed_baseline_ids:
        if (
            not isinstance(transition, Mapping)
            or transition.get("allow_exact_removed_record_set") is not True
            or len(removed_baseline_ids)
            != int(transition.get("expected_removed_records", -1))
            or json_sha({"record_ids": removed_baseline_ids})
            != str(transition.get("removed_record_ids_sha256") or "")
        ):
            raise InternalProvisionalModelViewError(
                "baseline retained-record lineage transition is not authorized"
            )
    elif isinstance(transition, Mapping) and int(
        transition.get("expected_removed_records", 0)
    ) != 0:
        raise InternalProvisionalModelViewError(
            "expected baseline lineage removal did not occur"
        )
    invalidated_baseline_ids = _baseline_cache_invalidation_ids(
        selection,
        baseline_ids,
        config.get("baseline_cache_invalidation"),
    )
    baseline_keep = np.asarray(
        [
            index
            for index, record_id in enumerate(baseline_ids)
            if record_id in selected_ids and record_id not in invalidated_baseline_ids
        ],
        dtype=np.int64,
    )
    reused_baseline_ids = [baseline_ids[index] for index in baseline_keep]
    baseline_positions = selected_index.loc[reused_baseline_ids].to_numpy(
        dtype=np.int64
    )
    baseline_value_array = baseline_values[list(TARGET_COLUMNS)].to_numpy(
        dtype=np.float32, copy=True
    )
    baseline_mask_array = baseline_mask[list(TARGET_COLUMNS)].to_numpy(
        dtype=bool, copy=True
    )
    baseline_training_mask_array = baseline_training_mask[
        list(TARGET_COLUMNS)
    ].to_numpy(dtype=bool, copy=True)
    baseline_interpolated_mask_array = baseline_interpolated_mask[
        list(TARGET_COLUMNS)
    ].to_numpy(dtype=bool, copy=True)
    _validate_baseline_target_arrays(
        baseline_value_array,
        baseline_mask_array,
        baseline_training_mask_array,
        baseline_interpolated_mask_array,
    )
    if diagnostics_manifest.get("target_policy") != config.get("target_policy"):
        raise InternalProvisionalModelViewError(
            "supplemental diagnostic target policy differs from successor"
        )
    diagnostics_mode = str(
        diagnostics_config.get("mode", "supplemental_subset_overlay")
    )
    if diagnostics_mode == "complete_baseline_decisions":
        if (
            diagnostics_decisions_path.resolve() != baseline_decisions_path.resolve()
            or sha256_path(diagnostics_manifest_path)
            != sha256_path(baseline_manifest_path)
            or len(supplemental_decisions)
            != int(diagnostics_config["expected_records"])
            or list(supplemental_decisions.columns) != list(baseline_decisions.columns)
            or supplemental_decisions["record_id"].astype(str).tolist()
            != baseline_decisions["record_id"].astype(str).tolist()
        ):
            raise InternalProvisionalModelViewError(
                "complete baseline diagnostic binding drifted"
            )
        restored_supplemental_diagnostic_records = 0
    elif diagnostics_mode == "supplemental_subset_overlay":
        baseline_decisions = _overlay_supplemental_diagnostics(
            baseline_decisions,
            supplemental_decisions,
            baseline_ids,
            baseline_mask_array.sum(axis=1).astype(np.int64),
            baseline_interpolated_mask_array.sum(axis=1).astype(np.int64),
            baseline_training_mask_array.sum(axis=1).astype(np.int64),
            int(diagnostics_config["expected_records"]),
        )
        restored_supplemental_diagnostic_records = len(supplemental_decisions)
    else:
        raise InternalProvisionalModelViewError(
            "baseline diagnostic binding mode is unsupported"
        )
    baseline_value_array = baseline_value_array[baseline_keep]
    baseline_mask_array = baseline_mask_array[baseline_keep]
    baseline_training_mask_array = baseline_training_mask_array[baseline_keep]
    baseline_interpolated_mask_array = baseline_interpolated_mask_array[baseline_keep]
    baseline_decisions = baseline_decisions.loc[
        baseline_decisions["record_id"].astype(str).isin(selected_ids)
    ].reset_index(drop=True)
    values[baseline_positions] = baseline_value_array
    mask[baseline_positions] = baseline_mask_array
    training_mask[baseline_positions] = baseline_training_mask_array
    interpolated_mask[baseline_positions] = baseline_interpolated_mask_array
    diagnostics.update(
        _inherit_baseline_diagnostics(
            baseline_decisions,
            reused_baseline_ids,
            baseline_positions,
            baseline_mask_array.sum(axis=1).astype(np.int64),
            baseline_interpolated_mask_array.sum(axis=1).astype(np.int64),
            baseline_training_mask_array.sum(axis=1).astype(np.int64),
        )
    )
    baseline_id_set = set(reused_baseline_ids)
    if (
        "record_id" not in baseline_decisions
        or "deterministic_exclusion_switch" not in baseline_decisions
        or baseline_decisions["record_id"].astype(str).duplicated().any()
    ):
        raise InternalProvisionalModelViewError(
            "baseline materialization decisions are invalid"
        )
    baseline_decisions = baseline_decisions.copy()
    baseline_decisions["record_id"] = baseline_decisions["record_id"].astype(str)
    baseline_decision_ids = set(baseline_decisions["record_id"])
    _validate_baseline_decision_subset(baseline_decision_ids, selected_ids)
    inherited_exclusions = baseline_decisions.loc[
        baseline_decisions["deterministic_exclusion_switch"].astype(bool)
    ].copy()
    if len(inherited_exclusions) != int(
        config["expected"]["cached_exclusion_decisions"]
    ):
        raise InternalProvisionalModelViewError(
            "baseline exclusion decision count drifted"
        )
    inherited_exclusion_ids = inherited_exclusions["record_id"].astype(str).tolist()
    if set(inherited_exclusion_ids) & baseline_id_set:
        raise InternalProvisionalModelViewError(
            "baseline retained and excluded record sets overlap"
        )
    inherited_exclusion_positions = selected_index.loc[
        inherited_exclusion_ids
    ].to_numpy(dtype=np.int64)
    diagnostics.update(
        _inherit_baseline_diagnostics(
            baseline_decisions,
            inherited_exclusion_ids,
            inherited_exclusion_positions,
            pd.to_numeric(
                inherited_exclusions["native_observed_grid_cells"], errors="raise"
            ).to_numpy(dtype=np.int64),
            pd.to_numeric(
                inherited_exclusions["interpolated_training_cells"], errors="raise"
            ).to_numpy(dtype=np.int64),
            pd.to_numeric(
                inherited_exclusions["training_target_cells"], errors="raise"
            ).to_numpy(dtype=np.int64),
        )
    )
    resolved_baseline_ids = baseline_id_set | set(inherited_exclusion_ids)
    scan_selection = selection.loc[
        ~selection["record_id"].astype(str).isin(resolved_baseline_ids)
    ]
    if len(scan_selection) != int(config["expected"]["incremental_target_records"]):
        raise InternalProvisionalModelViewError("incremental target record count drifted")
    parent_bindings: list[dict[str, Any]] = []
    adapters = config["target_adapters"]
    recovery_policy = config["target_policy"]["deterministic_recovery"]
    for relative_path, group in scan_selection.groupby("source_relative_path", sort=True):
        source_ids = set(group["source_id"].astype(str))
        source_hashes = set(group["source_sha256"].astype(str))
        if len(source_ids) != 1 or len(source_hashes) != 1:
            raise InternalProvisionalModelViewError("target parent binding is ambiguous")
        source_id = next(iter(source_ids))
        expected_sha = next(iter(source_hashes))
        path = _source_path(raw_root, str(relative_path))
        payload = _verified_payload(path, expected_sha)
        parent_bindings.append(
            {
                "source_id": source_id,
                "relative_path": str(relative_path).replace("\\", "/"),
                "sha256": expected_sha,
                "bytes": len(payload),
                "selected_records": len(group),
            }
        )
        adapter = adapters.get(source_id)
        if not isinstance(adapter, Mapping):
            raise InternalProvisionalModelViewError(f"target adapter absent: {source_id}")
        kind = str(adapter["kind"])
        if kind == "bco_long_identity":
            _materialize_bco_long(
                payload=payload,
                selection=group,
                values=values,
                mask=mask,
                wavelength_field=str(adapter["wavelength_field"]),
                target_field=str(adapter["target_field"]),
                training_mask=training_mask,
                interpolated_mask=interpolated_mask,
                recovery_policy=recovery_policy,
                diagnostics=diagnostics,
            )
        elif kind == "bco_3291_column_identity":
            _materialize_bco_3291(
                payload=payload,
                selection=group,
                values=values,
                mask=mask,
                training_mask=training_mask,
                interpolated_mask=interpolated_mask,
                recovery_policy=recovery_policy,
                diagnostics=diagnostics,
            )
        elif kind == "bco_921060_absorbance_to_napierian":
            _materialize_bco_921060(
                payload=payload,
                selection=group,
                values=values,
                mask=mask,
                training_mask=training_mask,
                interpolated_mask=interpolated_mask,
                recovery_policy=recovery_policy,
                diagnostics=diagnostics,
            )
        elif kind == "bco_921060_napierian_identity":
            _materialize_bco_921060_napierian_identity(
                payload=payload,
                selection=group,
                values=values,
                mask=mask,
                training_mask=training_mask,
                interpolated_mask=interpolated_mask,
                recovery_policy=recovery_policy,
                diagnostics=diagnostics,
            )
        elif kind == "seabass_standard_ag_identity":
            _materialize_seabass(
                payload=payload,
                selection=group,
                values=values,
                mask=mask,
                training_mask=training_mask,
                interpolated_mask=interpolated_mask,
                recovery_policy=recovery_policy,
                diagnostics=diagnostics,
                quality_policy=adapter.get("quality_policy"),
            )
        elif kind == "clivar_workbook_identity":
            _materialize_clivar_workbook(
                payload=payload,
                selection=group,
                values=values,
                mask=mask,
                sheet_name=str(adapter["sheet"]),
                expected_header_sha256=str(adapter["header_sha256"]),
                training_mask=training_mask,
                interpolated_mask=interpolated_mask,
                recovery_policy=None,
                diagnostics=diagnostics,
            )
        else:
            raise InternalProvisionalModelViewError(f"unsupported target adapter: {kind}")

    if not np.array_equal(training_mask, mask | interpolated_mask):
        raise InternalProvisionalModelViewError("three-mask set invariant failed")
    if np.any(mask & interpolated_mask):
        raise InternalProvisionalModelViewError("observed and interpolated masks overlap")
    if not np.all(
        (~training_mask) | (np.isfinite(values) & (values > 0))
    ):
        raise InternalProvisionalModelViewError("training target value invariant failed")
    for position in range(len(selection)):
        entry = diagnostics.setdefault(
            position,
            {
                "raw_positive_support_points": 0,
                "raw_positive_unique_wavelengths": 0,
                "raw_support_min_nm": math.nan,
                "raw_support_max_nm": math.nan,
                "raw_support_span_nm": 0.0,
                "native_observed_grid_cells": 0,
                "interpolated_training_cells": 0,
                "training_target_cells": 0,
                "maximum_interpolation_bracketing_gap_nm": 0.0,
                "duplicate_wavelength_groups": 0,
                "duplicate_wavelength_replicates": 0,
                "duplicate_wavelength_max_range": 0.0,
                "rejected_nonpositive_nonfinite_or_out_of_range_points": 0,
                "materialization_origin": "affected_parent_parsed_no_valid_support",
            },
        )
        entry.setdefault("source_quality_rule_id", "not_applicable_or_cached")
        entry.setdefault("source_quality_rejected_points", 0)
    observed_counts = mask.sum(axis=1).astype(np.int64)
    interpolated_counts = interpolated_mask.sum(axis=1).astype(np.int64)
    training_counts = training_mask.sum(axis=1).astype(np.int64)
    observed_counts[inherited_exclusion_positions] = pd.to_numeric(
        inherited_exclusions["native_observed_grid_cells"], errors="raise"
    ).to_numpy(dtype=np.int64)
    interpolated_counts[inherited_exclusion_positions] = pd.to_numeric(
        inherited_exclusions["interpolated_training_cells"], errors="raise"
    ).to_numpy(dtype=np.int64)
    training_counts[inherited_exclusion_positions] = pd.to_numeric(
        inherited_exclusions["training_target_cells"], errors="raise"
    ).to_numpy(dtype=np.int64)
    min_positive = int(config["target_policy"]["minimum_training_target_cells"])
    retained = training_counts >= min_positive
    diagnostic_frame = pd.DataFrame.from_records(
        [diagnostics[position] for position in range(len(selection))]
    )
    decisions = pd.concat(
        [
            pd.DataFrame(
                {
                    "record_id": selection["record_id"].astype(str),
                    "source_id": selection["source_id"].astype(str),
                    "native_observed_grid_cells": observed_counts,
                    "interpolated_training_cells": interpolated_counts,
                    "training_target_cells": training_counts,
                    "materialization_status": np.where(
                        retained,
                        "retained_internal_provisional",
                        "excluded_insufficient_safe_training_support",
                    ),
                    "deterministic_exclusion_switch": ~retained,
                }
            ).reset_index(drop=True),
            diagnostic_frame.drop(
                columns=[
                    "native_observed_grid_cells",
                    "interpolated_training_cells",
                    "training_target_cells",
                ]
            ).reset_index(drop=True),
        ],
        axis=1,
    )
    seabass_quality_policy = adapters["seabass_local_archive"].get("quality_policy")
    if isinstance(seabass_quality_policy, Mapping):
        exclusion_rule_ids = set(
            map(str, seabass_quality_policy.get("parent_exclusion_rule_ids", []))
        )
        expected_exclusions = int(
            seabass_quality_policy.get("expected_parent_exclusion_records", 0)
        )
        actual_exclusions = int(
            decisions["source_quality_rule_id"].astype(str).isin(exclusion_rule_ids).sum()
        )
        if actual_exclusions != expected_exclusions:
            raise InternalProvisionalModelViewError(
                "SeaBASS parent exclusion record count drifted"
            )
    model_selection = selection.loc[retained].reset_index(drop=True)
    model_selection["authority_sample_group_weight"] = pd.to_numeric(
        model_selection["sample_group_weight"], errors="coerce"
    )
    retained_group_sums = model_selection.groupby("sample_group_id")[
        "authority_sample_group_weight"
    ].transform("sum")
    if not np.all(np.isfinite(retained_group_sums) & (retained_group_sums > 0.0)):
        raise InternalProvisionalModelViewError(
            "retained sample-group weight reconciliation failed"
        )
    model_selection["sample_group_weight"] = (
        model_selection["authority_sample_group_weight"] / retained_group_sums
    )
    model_values = values[retained]
    model_mask = mask[retained]
    model_training_mask = training_mask[retained]
    model_interpolated_mask = interpolated_mask[retained]
    samples = _samples(model_selection, config)
    samples["authority_sample_group_weight"] = model_selection[
        "authority_sample_group_weight"
    ].to_numpy(dtype=float)
    samples["internal_provisional_split"], component_split = _balanced_component_split(
        samples,
        observed_counts[retained],
        training_counts[retained],
        config["split"],
    )
    component_role_counts = (
        samples.groupby("quotient_leakage_component_id")["internal_provisional_split"]
        .nunique()
        .to_numpy()
    )
    if not np.all(component_role_counts == 1):
        raise InternalProvisionalModelViewError("leakage component crosses split")
    required_roles = set(map(str, config["split"]["required_roles"]))
    observed_roles = set(samples["internal_provisional_split"].astype(str))
    if observed_roles != required_roles:
        raise InternalProvisionalModelViewError("internal provisional split roles drifted")
    if not samples.loc[
        samples["source"].eq("bco_dmo_927300"), "permanent_e16_exclusion"
    ].all():
        raise InternalProvisionalModelViewError("927300 permanent E16 exclusion drifted")

    if output_root.exists():
        raise InternalProvisionalModelViewError(f"refusing to overwrite: {output_root.name}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.staging-", dir=output_root.parent)
    )
    try:
        samples_path = staging / "samples.parquet"
        values_path = staging / "values.parquet"
        mask_path = staging / "observed_mask.parquet"
        training_mask_path = staging / "training_mask.parquet"
        interpolated_mask_path = staging / "interpolated_mask.parquet"
        decisions_path = staging / "materialization_decisions.parquet"
        splits_path = staging / "splits.parquet"
        component_split_path = staging / "component_split_balance.parquet"
        coverage_path = staging / "covariate_coverage.parquet"
        wavelength_coverage_path = staging / "source_wavelength_coverage.parquet"
        samples.to_parquet(samples_path, index=False, compression="zstd")
        pd.DataFrame(
            model_values, columns=TARGET_COLUMNS
        ).assign(sample_id=samples["sample_id"].to_numpy()).loc[
            :, ["sample_id", *TARGET_COLUMNS]
        ].to_parquet(values_path, index=False, compression="zstd")
        pd.DataFrame(
            model_mask, columns=TARGET_COLUMNS
        ).assign(sample_id=samples["sample_id"].to_numpy()).loc[
            :, ["sample_id", *TARGET_COLUMNS]
        ].to_parquet(mask_path, index=False, compression="zstd")
        pd.DataFrame(
            model_training_mask, columns=TARGET_COLUMNS
        ).assign(sample_id=samples["sample_id"].to_numpy()).loc[
            :, ["sample_id", *TARGET_COLUMNS]
        ].to_parquet(training_mask_path, index=False, compression="zstd")
        pd.DataFrame(
            model_interpolated_mask, columns=TARGET_COLUMNS
        ).assign(sample_id=samples["sample_id"].to_numpy()).loc[
            :, ["sample_id", *TARGET_COLUMNS]
        ].to_parquet(interpolated_mask_path, index=False, compression="zstd")
        decisions.to_parquet(decisions_path, index=False, compression="zstd")
        splits = samples[
            [
                "sample_id",
                "quotient_leakage_component_id",
                "sample_group_id",
                "sample_group_weight",
                "internal_provisional_split",
                "permission_pending",
                "permanent_e16_exclusion",
            ]
        ].copy()
        splits["deterministic_exclusion_switch"] = False
        splits.to_parquet(splits_path, index=False, compression="zstd")
        component_split.to_parquet(
            component_split_path, index=False, compression="zstd"
        )
        active = set(map(str, config["covariates"]["active_dynamic_features"]))
        coverage_rows = []
        for feature in [*DEFAULT_DYNAMIC_FEATURES, *DEFAULT_STATIC_FEATURES]:
            finite = int(np.isfinite(pd.to_numeric(samples[feature], errors="coerce")).sum())
            coverage_rows.append(
                {
                    "feature": feature,
                    "status": "active_train_fold_median_missingness"
                    if feature in active
                    else "disabled_constant_zero",
                    "finite_records": finite,
                    "missing_records": len(samples) - finite,
                }
            )
        coverage = pd.DataFrame(coverage_rows)
        coverage.to_parquet(coverage_path, index=False, compression="zstd")
        wavelength_rows: list[dict[str, Any]] = []
        for source_id, positions in samples.groupby("source", sort=True).indices.items():
            source_positions = np.asarray(positions, dtype=np.int64)
            source_record_count = len(source_positions)
            source_observed = model_mask[source_positions].sum(axis=0)
            source_training = model_training_mask[source_positions].sum(axis=0)
            source_interpolated = model_interpolated_mask[source_positions].sum(axis=0)
            for column, wavelength in enumerate(TARGET_WAVELENGTHS):
                wavelength_rows.append(
                    {
                        "source_id": str(source_id),
                        "wavelength_nm": int(wavelength),
                        "canonical_source_records": source_record_count,
                        "native_observed_records": int(source_observed[column]),
                        "native_observed_record_fraction": float(
                            source_observed[column] / source_record_count
                        ),
                        "training_target_records": int(source_training[column]),
                        "training_target_record_fraction": float(
                            source_training[column] / source_record_count
                        ),
                        "interpolated_training_records": int(
                            source_interpolated[column]
                        ),
                        "interpolated_training_record_fraction": float(
                            source_interpolated[column] / source_record_count
                        ),
                    }
                )
        wavelength_coverage = pd.DataFrame(wavelength_rows)
        if (
            int(wavelength_coverage["native_observed_records"].sum())
            != int(model_mask.sum())
            or int(wavelength_coverage["training_target_records"].sum())
            != int(model_training_mask.sum())
            or int(wavelength_coverage["interpolated_training_records"].sum())
            != int(model_interpolated_mask.sum())
        ):
            raise InternalProvisionalModelViewError(
                "source/wavelength target-cell reconciliation failed"
            )
        wavelength_coverage.to_parquet(
            wavelength_coverage_path, index=False, compression="zstd"
        )
        role_counts = Counter(samples["internal_provisional_split"].astype(str))
        source_counts = Counter(samples["source"].astype(str))
        if sum(role_counts.values()) != len(samples) or sum(source_counts.values()) != len(samples):
            raise InternalProvisionalModelViewError("model-view reconciliation failed")
        split_observed_cells = {
            role: int(model_mask[samples["internal_provisional_split"].eq(role)].sum())
            for role in sorted(role_counts)
        }
        split_training_cells = {
            role: int(
                model_training_mask[samples["internal_provisional_split"].eq(role)].sum()
            )
            for role in sorted(role_counts)
        }
        parent_set_sha = json_sha(
            {
                "parents": sorted(
                    parent_bindings,
                    key=lambda row: (row["source_id"], row["relative_path"]),
                ),
                "baseline_model_view_manifest_sha256": sha256_path(
                    baseline_manifest_path
                ),
                "baseline_diagnostics_manifest_sha256": sha256_path(
                    diagnostics_manifest_path
                ),
            }
        )
        artifacts = {
            "samples": _artifact_record(samples_path, len(samples), list(samples.columns)),
            "values": _artifact_record(
                values_path, len(samples), ["sample_id", *TARGET_COLUMNS]
            ),
            "observed_mask": _artifact_record(
                mask_path, len(samples), ["sample_id", *TARGET_COLUMNS]
            ),
            "training_mask": _artifact_record(
                training_mask_path, len(samples), ["sample_id", *TARGET_COLUMNS]
            ),
            "interpolated_mask": _artifact_record(
                interpolated_mask_path,
                len(samples),
                ["sample_id", *TARGET_COLUMNS],
            ),
            "materialization_decisions": _artifact_record(
                decisions_path, len(decisions), list(decisions.columns)
            ),
            "splits": _artifact_record(splits_path, len(splits), list(splits.columns)),
            "component_split_balance": _artifact_record(
                component_split_path,
                len(component_split),
                list(component_split.columns),
            ),
            "covariate_coverage": _artifact_record(
                coverage_path, len(coverage), list(coverage.columns)
            ),
            "source_wavelength_coverage": _artifact_record(
                wavelength_coverage_path,
                len(wavelength_coverage),
                list(wavelength_coverage.columns),
            ),
        }
        interpolation_sensitivity: dict[str, Any] = {}
        for raw_threshold in recovery_policy.get(
            "sensitivity_maximum_bracketing_gaps_nm", []
        ):
            label = str(raw_threshold).replace(".", "p")
            column = f"sensitivity_interpolated_cells_max_gap_{label}_nm"
            sensitivity_cells = decisions[column].fillna(0).to_numpy(dtype=np.int64)
            sensitivity_training_cells = observed_counts + sensitivity_cells
            interpolation_sensitivity[str(raw_threshold)] = {
                "materializable_records": int(
                    (sensitivity_training_cells >= min_positive).sum()
                ),
                "interpolated_training_cells": int(sensitivity_cells.sum()),
            }
        implementation_sha = json_sha(
            {
                "run": inspect.getsource(run_internal_provisional_model_view),
                "finalize": inspect.getsource(_finalize_raw_spectrum),
                "store_raw_spectrum": inspect.getsource(_store_raw_spectrum),
                "depth_qc": inspect.getsource(_sanitize_depth_values),
                "samples": inspect.getsource(_samples),
                "baseline_decision_subset": inspect.getsource(
                    _validate_baseline_decision_subset
                ),
                "baseline_cache_invalidation": inspect.getsource(
                    _baseline_cache_invalidation_ids
                ),
                "canonical_quality_flag": inspect.getsource(
                    _canonical_quality_flag
                ),
                "seabass_parent_exclusion_rule": inspect.getsource(
                    _seabass_parent_exclusion_rule
                ),
                "seabass_quality_rule": inspect.getsource(_seabass_quality_rule),
                "seabass": inspect.getsource(_materialize_seabass),
                "bco_long": inspect.getsource(_materialize_bco_long),
                "bco_3291": inspect.getsource(_materialize_bco_3291),
                "bco_921060": inspect.getsource(_materialize_bco_921060),
                "bco_921060_napierian_identity": inspect.getsource(
                    _materialize_bco_921060_napierian_identity
                ),
                "clivar_workbook": inspect.getsource(_materialize_clivar_workbook),
            }
        )
        manifest = {
            "schema_version": 1,
            "artifact_id": str(config["artifact_id"]),
            "status": "completed_internal_provisional_model_view_and_split",
            "release_tier": "internal_provisional_permission_pending",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "eligibility_manifest_sha256": sha256_path(manifest_path),
            "baseline_model_view_manifest_sha256": sha256_path(
                baseline_manifest_path
            ),
            "baseline_diagnostics_manifest_sha256": sha256_path(
                diagnostics_manifest_path
            ),
            "config_sha256": sha256_path(config_path),
            "implementation_sha256": implementation_sha,
            "parent_file_set_sha256": parent_set_sha,
            "counts": {
                "quotient_representatives_requested": len(selection),
                "materialized_model_view_records": len(samples),
                "materialization_excluded_records": int((~retained).sum()),
                "observed_target_cells": int(model_mask.sum()),
                "training_target_cells": int(model_training_mask.sum()),
                "interpolated_training_cells": int(model_interpolated_mask.sum()),
                "duplicate_wavelength_aggregated_records": int(
                    (
                        decisions.loc[retained, "duplicate_wavelength_groups"]
                        .fillna(0)
                        .to_numpy(dtype=float)
                        > 0
                    ).sum()
                ),
                "reused_baseline_records": len(reused_baseline_ids),
                "invalidated_baseline_records": len(invalidated_baseline_ids),
                "invalidated_baseline_records_by_source": dict(
                    sorted(
                        Counter(
                            selection.loc[
                                selection["record_id"].astype(str).isin(
                                    invalidated_baseline_ids
                                ),
                                "source_id",
                            ].astype(str)
                        ).items()
                    )
                ),
                "removed_baseline_lineage_records": len(removed_baseline_ids),
                "reused_baseline_exclusion_decisions": len(inherited_exclusions),
                "restored_supplemental_diagnostic_records": (
                    restored_supplemental_diagnostic_records
                ),
                "affected_parent_rescanned_records": len(scan_selection),
                "affected_parent_files": len(parent_bindings),
                "source_quality_rejected_target_points": int(
                    pd.to_numeric(
                        decisions["source_quality_rejected_points"], errors="raise"
                    ).sum()
                ),
                "source_quality_rule_records": dict(
                    sorted(
                        Counter(
                            decisions["source_quality_rule_id"].astype(str)
                        ).items()
                    )
                ),
                "source_records": dict(sorted(source_counts.items())),
                "split_records": dict(sorted(role_counts.items())),
                "split_observed_target_cells": split_observed_cells,
                "split_training_target_cells": split_training_cells,
                "quotient_leakage_components": int(
                    samples["quotient_leakage_component_id"].nunique()
                ),
                "maximum_quotient_component_representatives": int(
                    samples.groupby("quotient_leakage_component_id").size().max()
                ),
                "sample_groups": int(samples["sample_group_id"].nunique()),
                "permission_pending_records": int(samples["permission_pending"].sum()),
                "redistribution_pending_records": int(samples["redistribution_pending"].sum()),
                "publication_pending_records": int(samples["publication_pending"].sum()),
                "depth_qc_actions": dict(
                    sorted(Counter(samples["depth_qc_action"].astype(str)).items())
                ),
            },
            "target_policy": config["target_policy"],
            "target_cell_reporting": {
                "native_observed_cells": int(model_mask.sum()),
                "training_target_cells": int(model_training_mask.sum()),
                "interpolated_training_cells": int(model_interpolated_mask.sum()),
                "source_by_wavelength_artifact": "source_wavelength_coverage",
                "source_by_wavelength_denominator": "canonical_source_records",
                "interpolated_cells_in_native_observed_numerator": False,
            },
            "interpolation_sensitivity_by_maximum_bracketing_gap_nm": interpolation_sensitivity,
            "covariate_policy": config["covariates"],
            "split_readiness": {
                "internal_provisional_training_ready": True,
                "publication_authoritative_training_ready": False,
                "complete_leakage_components_do_not_cross_split": True,
                "quotient_leakage_components_do_not_cross_split": True,
                "sample_groups_do_not_cross_split": True,
                "deterministic_permission_exclusion_switch_available": True,
                "test_blind_publication_claim_allowed": False,
            },
            "artifacts": artifacts,
            "checks": {
                "raw_parent_hashes_verified_before_parse": True,
                "baseline_diagnostic_binding_mode": diagnostics_mode,
                "raw_target_values_storage": "ignored_local_only",
                "raw_target_values_in_tracked_files": False,
                "target_derived_covariates": False,
                "seabass_abs_ag_selected": False,
                "seabass_ag_transform": "identity_already_napierian_m_inverse",
                "seabass_quality_policy": adapters["seabass_local_archive"].get(
                    "quality_policy"
                ),
                "seabass_unrecognized_quality_semantics_fail_closed": (
                    adapters["seabass_local_archive"]
                    .get("quality_policy", {})
                    .get("unrecognized_quality_semantics")
                    == "reject_all_target_points"
                ),
                "bco_dmo_921060_adapter": dict(adapters["bco_dmo_921060"]),
                "clivar_ag_transform": "identity_already_napierian_m_inverse",
                "clivar_nonpositive_cells_interpolated": False,
                "nonregular_wavelength_policy": "bounded_within_hull_interpolation_separate_training_mask",
                "training_mask_separate_from_native_observed_mask": True,
                "interpolated_cells_count_as_observed": False,
                "source_by_wavelength_native_coverage_reported": True,
                "exact_spectrum_canonical_sampling_only": True,
                "exact_sample_distinct_spectra_retained": True,
                "near_overlap_distinct_spectra_retained": True,
                "sample_group_weight_sums_equal_one": True,
                "near_component_weight_normalization": False,
                "duplicate_wavelength_aggregation": "deterministic_arithmetic_mean",
                "bco_dmo_927300_permanent_e16_exclusion": True,
                "e16_evaluator_allowed": False,
                "e23_calibration_allowed": False,
            },
        }
        output_manifest = staging / "internal_provisional_model_view_manifest.json"
        output_manifest.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (staging / "PUBLICATION_COMMIT.json").write_text(
            json.dumps(
                {
                    "status": "committed",
                    "manifest": output_manifest.name,
                    "manifest_sha256": sha256_path(output_manifest),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output_root)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


__all__ = [
    "InternalProvisionalModelViewError",
    "run_internal_provisional_model_view",
]

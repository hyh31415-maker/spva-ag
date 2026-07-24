from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

import pandas as pd


REQUIRED_RUN_FIELDS: tuple[str, ...] = (
    "experiment_id",
    "variant",
    "split",
    "seed",
    "commit",
    "data_hash",
    "config_hash",
    "status",
    "created_at_utc",
)
IDENTITY_FIELDS: tuple[str, ...] = (
    "experiment_id",
    "variant",
    "split",
    "seed",
    "commit",
    "data_hash",
    "config_hash",
)


def _normalize_record(record: Mapping[str, object]) -> dict[str, str]:
    missing = [field for field in REQUIRED_RUN_FIELDS if field not in record]
    if missing:
        raise ValueError(f"Missing required registry field(s): {missing}")
    normalized: dict[str, str] = {}
    for field in REQUIRED_RUN_FIELDS:
        value = record[field]
        normalized[field] = "" if value is None else str(value)
    return normalized


def _read_registry(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=list(REQUIRED_RUN_FIELDS))
    frame = pd.read_csv(path, dtype=str).fillna("")
    missing = [field for field in REQUIRED_RUN_FIELDS if field not in frame.columns]
    if missing:
        raise ValueError(f"Existing registry is missing required field(s): {missing}")
    return frame.loc[:, list(REQUIRED_RUN_FIELDS)].copy()


def _identity_mask(frame: pd.DataFrame, record: Mapping[str, str]) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for field in IDENTITY_FIELDS:
        mask &= frame[field].astype(str) == str(record[field])
    return mask


def _write_atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.tmp")
    with temp_path.open("w", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, index=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, path)


def register_run(registry_path: Path, record: Mapping[str, object]) -> pd.DataFrame:
    normalized = _normalize_record(record)
    registry = _read_registry(Path(registry_path))
    if not registry.empty and _identity_mask(registry, normalized).any():
        identity = ", ".join(f"{field}={normalized[field]}" for field in IDENTITY_FIELDS)
        raise ValueError(f"Duplicate run identity: {identity}")

    updated = pd.concat([registry, pd.DataFrame([normalized])], ignore_index=True)
    updated = updated.loc[:, list(REQUIRED_RUN_FIELDS)].sort_values(
        list(IDENTITY_FIELDS),
        kind="mergesort",
    )
    updated = updated.reset_index(drop=True)
    _write_atomic_csv(Path(registry_path), updated)
    return updated


__all__ = ["IDENTITY_FIELDS", "REQUIRED_RUN_FIELDS", "register_run"]

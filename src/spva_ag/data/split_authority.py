from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd


FORMAL_SPLITS = (
    "operational_pangaea",
    "strict_pangaea",
    "seabass_internal",
    "coastal_open",
    "geographic_block",
    "cruise_experiment",
)
ALLOWED_ROLES = frozenset({"train", "validation", "test"})


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_metadata_sha256(samples: pd.DataFrame) -> str:
    """Hash the exact sample/source mapping without reading target values."""
    required = {"sample_id", "source"}
    missing = sorted(required.difference(samples.columns))
    if missing:
        raise ValueError(f"sample metadata missing required column(s): {missing}")
    metadata = samples[["sample_id", "source"]].copy()
    if metadata.isna().any().any():
        raise ValueError("sample_id and source must be non-null")
    metadata["sample_id"] = metadata["sample_id"].astype(str)
    metadata["source"] = metadata["source"].astype(str)
    if metadata["sample_id"].duplicated().any():
        raise ValueError("sample_id must be unique in sample metadata")
    metadata = metadata.sort_values("sample_id", kind="mergesort")
    digest = hashlib.sha256()
    for row in metadata.itertuples(index=False, name=None):
        digest.update(
            (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
        )
    return digest.hexdigest()


def _joined_metadata(samples: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    required_samples = {"sample_id", "source"}
    required_splits = {"sample_id", "random", "cruise_or_experiment_holdout", *FORMAL_SPLITS}
    missing_samples = sorted(required_samples.difference(samples.columns))
    missing_splits = sorted(required_splits.difference(splits.columns))
    if missing_samples:
        raise ValueError(f"sample metadata missing required column(s): {missing_samples}")
    if missing_splits:
        raise ValueError(f"split table missing required column(s): {missing_splits}")
    if samples["sample_id"].duplicated().any() or splits["sample_id"].duplicated().any():
        raise ValueError("sample_id must be unique in both metadata and split tables")
    joined = splits.merge(
        samples[["sample_id", "source"]],
        on="sample_id",
        how="left",
        validate="one_to_one",
    )
    if joined["source"].isna().any() or len(joined) != len(samples):
        raise ValueError("sample metadata and split table must contain identical sample_id sets")
    for split in FORMAL_SPLITS:
        roles = set(joined[split].astype(str).unique())
        if roles != ALLOWED_ROLES:
            raise ValueError(
                f"{split} roles must be exactly {sorted(ALLOWED_ROLES)}; found {sorted(roles)}"
            )
    return joined


def summarize_frozen_split_authority(
    samples: pd.DataFrame,
    splits: pd.DataFrame,
) -> dict[str, Any]:
    joined = _joined_metadata(samples, splits)
    source = joined["source"].astype(str).str.casefold()
    tests = {split: joined[split].astype(str).eq("test") for split in FORMAL_SPLITS}
    role_counts = {
        split: {
            role: int(joined[split].astype(str).eq(role).sum())
            for role in ("train", "validation", "test")
        }
        for split in FORMAL_SPLITS
    }
    source_role_counts: dict[str, dict[str, int]] = {}
    for split in FORMAL_SPLITS:
        counts = joined.groupby([split, "source"], dropna=False).size()
        source_role_counts[split] = {
            f"{role}|{source_name}": int(value)
            for (role, source_name), value in sorted(counts.items())
        }
    overlaps: dict[str, dict[str, int]] = {}
    for left_index, left in enumerate(FORMAL_SPLITS):
        overlaps[left] = {
            right: int((tests[left] & tests[right]).sum())
            for right in FORMAL_SPLITS[left_index:]
        }
    seabass_expected = joined["random"].astype(str).where(source.eq("seabass"), "train")
    semantic_checks = {
        "operational_pangaea_identical_to_random": bool(
            joined["operational_pangaea"].astype(str).equals(joined["random"].astype(str))
        ),
        "cruise_experiment_identical_to_preexisting_cruise_holdout": bool(
            joined["cruise_experiment"]
            .astype(str)
            .equals(joined["cruise_or_experiment_holdout"].astype(str))
        ),
        "seabass_internal_is_random_for_seabass_and_train_otherwise": bool(
            joined["seabass_internal"].astype(str).equals(seabass_expected)
        ),
        "strict_pangaea_test_is_exactly_pangaea_source": bool(
            tests["strict_pangaea"].equals(source.eq("pangaea"))
        ),
    }
    return {
        "n_rows": int(len(joined)),
        "source_metadata_sha256": source_metadata_sha256(samples),
        "role_counts": role_counts,
        "source_role_counts": source_role_counts,
        "test_overlap_counts": overlaps,
        "semantic_checks": semantic_checks,
    }


def validate_frozen_split_authority(
    summary: Mapping[str, Any],
    contract: Mapping[str, Any],
    *,
    split_sha256: str,
) -> None:
    authority = contract.get("assignment_authority", {})
    if split_sha256 != authority.get("sha256"):
        raise ValueError("frozen split SHA256 does not match the tracked authority")
    if int(summary["n_rows"]) != int(authority.get("n_rows", -1)):
        raise ValueError("frozen split row count does not match the tracked authority")
    if summary["source_metadata_sha256"] != authority.get("source_metadata_sha256"):
        raise ValueError("source metadata SHA256 does not match the tracked authority")
    for key in ("role_counts", "test_overlap_counts", "semantic_checks"):
        expected = authority.get(key)
        if summary[key] != expected:
            raise ValueError(f"frozen split {key} does not match the tracked authority")


__all__ = [
    "ALLOWED_ROLES",
    "FORMAL_SPLITS",
    "sha256_file",
    "source_metadata_sha256",
    "summarize_frozen_split_authority",
    "validate_frozen_split_authority",
]

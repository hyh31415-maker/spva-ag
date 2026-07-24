from __future__ import annotations

from dataclasses import replace

import pandas as pd

from spva_ag.training.runner import (
    SPVAAgTrainingConfig,
    _split_positions as _production_split_positions,
)


def diagnostic_v1_split_positions(
    sample_ids: pd.Series,
    config: SPVAAgTrainingConfig,
    *,
    samples: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Resolve a pooled v1 split without weakening the production runner."""

    if config.validation_policy != "pooled_train_validation":
        raise ValueError(
            "v1 split diagnostic requires validation_policy=pooled_train_validation"
        )
    if not config.sample_group_weighting:
        raise ValueError("v1 split diagnostic requires sample-group weighting")
    if not config.splits_table:
        raise ValueError("v1 split diagnostic requires a split table")
    if samples is None or config.sample_group_column not in samples:
        raise ValueError("v1 split diagnostic serving sample-group identity missing")

    split_table = pd.read_parquet(config.splits_table)
    required = {"sample_id", config.sample_group_column, config.split_column}
    missing = sorted(required - set(split_table.columns))
    if missing:
        raise ValueError(f"v1 split diagnostic split fields missing: {missing}")
    serving_groups = pd.DataFrame(
        {
            "sample_id": samples["sample_id"].astype(str),
            "_serving_sample_group": samples[config.sample_group_column].astype(str),
        }
    )
    split_groups = split_table[["sample_id", config.sample_group_column]].copy()
    split_groups["sample_id"] = split_groups["sample_id"].astype(str)
    if split_groups["sample_id"].duplicated().any():
        raise ValueError("v1 split diagnostic sample IDs are duplicated")
    group_identity = split_groups.merge(
        serving_groups,
        on="sample_id",
        how="left",
        validate="one_to_one",
    )
    if group_identity["_serving_sample_group"].isna().any():
        raise ValueError("v1 split diagnostic sample-group join is incomplete")
    if (
        not group_identity[config.sample_group_column]
        .astype(str)
        .equals(group_identity["_serving_sample_group"].astype(str))
    ):
        raise ValueError("v1 split diagnostic sample-group identity drifted")

    production_compatible = replace(config, sample_group_weighting=False)
    return _production_split_positions(
        sample_ids,
        production_compatible,
        samples=samples,
    )


__all__ = ["diagnostic_v1_split_positions"]

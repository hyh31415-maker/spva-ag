from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import pandas as pd

from spva_ag.data.build_model_view import TARGET_COLUMNS, TARGET_WAVELENGTHS
from spva_ag.models.spva_ag_v1 import DEFAULT_DYNAMIC_FEATURES, DEFAULT_STATIC_FEATURES


@dataclass(frozen=True)
class SPVAAgModelView:
    samples: pd.DataFrame
    dynamic: np.ndarray
    static: np.ndarray
    values: np.ndarray
    observed_mask: np.ndarray
    wavelengths: np.ndarray
    dynamic_features: list[str]
    static_features: list[str]


@dataclass(frozen=True)
class SPVAAgServingView:
    """Serving predictors and metadata, with no target arrays attached."""

    samples: pd.DataFrame
    dynamic: np.ndarray
    static: np.ndarray
    wavelengths: np.ndarray
    dynamic_features: list[str]
    static_features: list[str]
    model_view_dir: Path


@dataclass(frozen=True)
class SPVAAgFitView:
    """Compact target-bearing view containing only explicitly requested fit rows."""

    samples: pd.DataFrame
    dynamic: np.ndarray
    static: np.ndarray
    values: np.ndarray
    observed_mask: np.ndarray
    training_mask: np.ndarray
    interpolated_mask: np.ndarray
    wavelengths: np.ndarray
    dynamic_features: list[str]
    static_features: list[str]
    sample_ids: tuple[str, ...]


class TargetStoreQuery(Protocol):
    def __call__(
        self,
        path: Path,
        sample_ids: tuple[str, ...],
        columns: tuple[str, ...],
    ) -> pd.DataFrame: ...


def _validate_serving_samples(samples: pd.DataFrame) -> None:
    missing_dynamic = [column for column in DEFAULT_DYNAMIC_FEATURES if column not in samples]
    missing_static = [column for column in DEFAULT_STATIC_FEATURES if column not in samples]
    if "sample_id" not in samples or missing_dynamic or missing_static:
        raise ValueError(
            "Model view missing required serving columns: "
            f"sample_id={'sample_id' not in samples}; dynamic={missing_dynamic}; "
            f"static={missing_static}"
        )
    sample_ids = samples["sample_id"].astype(str)
    if sample_ids.duplicated().any():
        raise ValueError("Model-view serving sample IDs must be unique")


def load_serving_view(model_view_dir: str | Path) -> SPVAAgServingView:
    """Load metadata and predictors without opening either target store."""

    root = Path(model_view_dir)
    samples = pd.read_parquet(root / "samples.parquet")
    _validate_serving_samples(samples)
    samples = samples.copy()
    samples["sample_id"] = samples["sample_id"].astype(str)
    return SPVAAgServingView(
        samples=samples,
        dynamic=samples[list(DEFAULT_DYNAMIC_FEATURES)].to_numpy(dtype=np.float32),
        static=samples[list(DEFAULT_STATIC_FEATURES)].to_numpy(dtype=np.float32),
        wavelengths=np.asarray(TARGET_WAVELENGTHS, dtype=np.int16),
        dynamic_features=list(DEFAULT_DYNAMIC_FEATURES),
        static_features=list(DEFAULT_STATIC_FEATURES),
        model_view_dir=root,
    )


def query_fit_target_store(
    path: Path,
    sample_ids: tuple[str, ...],
    columns: tuple[str, ...],
) -> pd.DataFrame:
    """Materialize only requested target rows at the Python process boundary."""

    import pyarrow.dataset as ds

    table = ds.dataset(path, format="parquet").to_table(
        columns=list(columns),
        filter=ds.field("sample_id").isin(list(sample_ids)),
    )
    return table.to_pandas()


def _ordered_target_rows(
    frame: pd.DataFrame,
    requested_ids: tuple[str, ...],
    *,
    store_name: str,
) -> pd.DataFrame:
    required = ["sample_id", *TARGET_COLUMNS]
    missing = [column for column in required if column not in frame]
    unexpected = [column for column in frame if column not in required]
    if missing or unexpected:
        raise ValueError(
            f"{store_name} target-store schema mismatch: "
            f"missing={missing}; unexpected={unexpected}"
        )
    ordered = frame[required].copy()
    ordered["sample_id"] = ordered["sample_id"].astype(str)
    if ordered["sample_id"].duplicated().any():
        raise ValueError(f"{store_name} target store returned duplicate sample IDs")
    returned_ids = tuple(ordered["sample_id"].tolist())
    if set(returned_ids) != set(requested_ids) or len(returned_ids) != len(requested_ids):
        raise ValueError(
            f"{store_name} target store must return the exact requested sample IDs"
        )
    return ordered.set_index("sample_id", drop=False).loc[list(requested_ids)].reset_index(drop=True)


def load_fit_view(
    serving_view: SPVAAgServingView | str | Path,
    sample_ids: Sequence[str],
    *,
    target_store_query: TargetStoreQuery | None = None,
) -> SPVAAgFitView:
    """Load an ordered compact fit view for exactly ``sample_ids``.

    Parquet may scan row-group bytes containing other rows. The enforced
    contract is that no unrequested target row is returned to Python.
    """

    serving = (
        serving_view
        if isinstance(serving_view, SPVAAgServingView)
        else load_serving_view(serving_view)
    )
    requested_ids = tuple(str(sample_id) for sample_id in sample_ids)
    if not requested_ids:
        raise ValueError("Fit target request must contain at least one sample ID")
    if len(set(requested_ids)) != len(requested_ids):
        raise ValueError("Fit target request sample IDs must be unique")
    serving_ids = serving.samples["sample_id"].astype(str)
    positions_by_id = pd.Series(np.arange(len(serving_ids), dtype=int), index=serving_ids)
    missing_serving = [sample_id for sample_id in requested_ids if sample_id not in positions_by_id]
    if missing_serving:
        raise ValueError(f"Fit sample IDs missing from serving view: {missing_serving[:5]}")

    query = target_store_query or query_fit_target_store
    columns = tuple(["sample_id", *TARGET_COLUMNS])
    values_frame = _ordered_target_rows(
        query(serving.model_view_dir / "values.parquet", requested_ids, columns),
        requested_ids,
        store_name="values",
    )
    mask_frame = _ordered_target_rows(
        query(serving.model_view_dir / "observed_mask.parquet", requested_ids, columns),
        requested_ids,
        store_name="observed_mask",
    )
    training_mask_path = serving.model_view_dir / "training_mask.parquet"
    interpolated_mask_path = serving.model_view_dir / "interpolated_mask.parquet"
    if training_mask_path.is_file():
        training_mask_frame = _ordered_target_rows(
            query(training_mask_path, requested_ids, columns),
            requested_ids,
            store_name="training_mask",
        )
    else:
        training_mask_frame = mask_frame.copy()
    if interpolated_mask_path.is_file():
        interpolated_mask_frame = _ordered_target_rows(
            query(interpolated_mask_path, requested_ids, columns),
            requested_ids,
            store_name="interpolated_mask",
        )
    else:
        interpolated_mask_frame = training_mask_frame.copy()
        interpolated_mask_frame.loc[:, list(TARGET_COLUMNS)] = False
    values = values_frame[list(TARGET_COLUMNS)].apply(pd.to_numeric, errors="coerce").to_numpy(
        dtype=np.float32
    )
    observed_mask = mask_frame[list(TARGET_COLUMNS)].to_numpy(dtype=bool, copy=True)
    training_mask = training_mask_frame[list(TARGET_COLUMNS)].to_numpy(
        dtype=bool, copy=True
    )
    interpolated_mask = interpolated_mask_frame[list(TARGET_COLUMNS)].to_numpy(
        dtype=bool, copy=True
    )
    finite_positive = np.isfinite(values) & (values > 0)
    if not np.all((~training_mask) | finite_positive):
        raise ValueError("Training mask includes a nonfinite or nonpositive target")
    if np.any(observed_mask & interpolated_mask):
        raise ValueError("Observed and interpolated fit masks overlap")
    if not np.array_equal(training_mask, observed_mask | interpolated_mask):
        raise ValueError("Fit target masks violate the three-mask set contract")
    if not training_mask.any():
        raise ValueError("Fit target request has no training target support")

    positions = positions_by_id.loc[list(requested_ids)].to_numpy(dtype=int)
    return SPVAAgFitView(
        samples=serving.samples.iloc[positions].reset_index(drop=True).copy(),
        dynamic=serving.dynamic[positions].copy(),
        static=serving.static[positions].copy(),
        values=values,
        observed_mask=observed_mask,
        training_mask=training_mask,
        interpolated_mask=interpolated_mask,
        wavelengths=serving.wavelengths.copy(),
        dynamic_features=list(serving.dynamic_features),
        static_features=list(serving.static_features),
        sample_ids=requested_ids,
    )


def load_model_view(model_view_dir: str | Path) -> SPVAAgModelView:
    root = Path(model_view_dir)
    samples = pd.read_parquet(root / "samples.parquet")
    values = pd.read_parquet(root / "values.parquet")
    mask = pd.read_parquet(root / "observed_mask.parquet")
    missing_dynamic = [column for column in DEFAULT_DYNAMIC_FEATURES if column not in samples]
    missing_static = [column for column in DEFAULT_STATIC_FEATURES if column not in samples]
    missing_targets = [column for column in TARGET_COLUMNS if column not in values or column not in mask]
    if missing_dynamic or missing_static or missing_targets:
        raise ValueError(
            "Model view missing required columns: "
            f"dynamic={missing_dynamic}; static={missing_static}; target={missing_targets}"
        )
    sample_ids = samples["sample_id"].astype(str).tolist()
    value_ids_present = "sample_id" in values
    mask_ids_present = "sample_id" in mask
    if value_ids_present != mask_ids_present:
        raise ValueError("Model-view target artifact ID schemas disagree")
    if value_ids_present:
        if (
            values["sample_id"].astype(str).tolist() != sample_ids
            or mask["sample_id"].astype(str).tolist() != sample_ids
        ):
            raise ValueError(
                "Model-view target artifact sample order differs from samples"
            )
    elif len(values) != len(samples) or len(mask) != len(samples):
        raise ValueError("Legacy row-ordered target artifact length differs from samples")
    observed_mask = mask[list(TARGET_COLUMNS)].to_numpy(dtype=bool)
    target_values = values[list(TARGET_COLUMNS)].to_numpy(dtype=np.float32)
    if not np.all((~observed_mask) | (np.isfinite(target_values) & (target_values > 0))):
        raise ValueError("Observed mask includes a nonfinite or nonpositive target")
    return SPVAAgModelView(
        samples=samples,
        dynamic=samples[list(DEFAULT_DYNAMIC_FEATURES)].to_numpy(dtype=np.float32),
        static=samples[list(DEFAULT_STATIC_FEATURES)].to_numpy(dtype=np.float32),
        values=target_values,
        observed_mask=observed_mask,
        wavelengths=np.asarray(TARGET_WAVELENGTHS, dtype=np.int16),
        dynamic_features=list(DEFAULT_DYNAMIC_FEATURES),
        static_features=list(DEFAULT_STATIC_FEATURES),
    )


__all__ = [
    "SPVAAgFitView",
    "SPVAAgModelView",
    "SPVAAgServingView",
    "TargetStoreQuery",
    "load_fit_view",
    "load_model_view",
    "load_serving_view",
    "query_fit_target_store",
]

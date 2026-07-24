"""Pure transforms for the r5 complete-covariate satellite stage."""

from __future__ import annotations

import json
import hashlib
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from typing import Sequence

import h5py
import numpy as np
import yaml

from spva_ag.data.v2_complete_covariates import (
    CompleteCovariateError,
    interpolate_spectrum_within_hull,
    load_complete_covariate_config,
    require_sha256,
    sha256_path,
)


EARTH_RADIUS_KM = 6371.0088
SOURCE_CUTOFF_MONTH = "2025-12"
EXACT_MONTH_SENSOR_ORDER = (
    "modis_aqua",
    "pace_oci",
    "viirs_noaa21",
    "viirs_noaa20",
    "viirs_snpp",
    "seawifs",
)


def load_satellite_materialization_config(path: Path) -> dict[str, Any]:
    """Load the exact r1 execution overlay and its hash-bound r5 policy."""

    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise CompleteCovariateError(
            "invalid satellite materialization config"
        ) from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != 1
        or payload.get("materialization_id")
        != "v2_complete_satellite_r11_20260716_r1"
    ):
        raise CompleteCovariateError("unexpected satellite materialization config")
    authority = payload.get("authority") or {}
    parent_name = str(authority.get("complete_covariate_config", ""))
    if Path(parent_name).name != parent_name:
        raise CompleteCovariateError("satellite policy config must be a filename")
    parent_path = path.parent / parent_name
    require_sha256(
        parent_path,
        str(authority.get("complete_covariate_config_sha256", "")),
        "r5 complete-covariate config",
    )
    parent = load_complete_covariate_config(parent_path)
    if parent["preparation_id"] != "v2_complete_covariate_r11_20260716_r5":
        raise CompleteCovariateError("satellite materialization parent is not r5")
    if (
        int(authority.get("expected_source_records", -1)) != 20
        or int(authority.get("expected_parent_files", -1)) != 7_225
        or int(authority.get("expected_parent_bytes", -1)) != 228_377_334_253
        or int(authority.get("expected_r11_rows", -1)) != 346_315
    ):
        raise CompleteCovariateError("satellite materialization authority drift")
    catalog_hash = str(authority.get("satellite_catalog_report_sha256", ""))
    if len(catalog_hash) != 64 or any(
        character not in "0123456789abcdef" for character in catalog_hash
    ):
        raise CompleteCovariateError("satellite catalog report hash is invalid")

    execution = payload.get("execution") or {}
    if execution.get("stage_order") != [
        "calibration",
        "modis_climatology",
        "r11_sample_selection",
    ]:
        raise CompleteCovariateError("satellite execution stage order drift")
    if (
        int(execution.get("concurrency", -1)) != 1
        or int(execution.get("source_hash_chunk_bytes", -1)) != 16_777_216
        or int(execution.get("memory_ceiling_bytes", -1)) != 12_884_901_888
        or execution.get("no_overwrite") is not True
        or execution.get("parent_rehash_before_first_scientific_read_in_each_process_stage")
        is not True
    ):
        raise CompleteCovariateError("satellite execution resource contract drift")
    blocks = payload.get("native_blocks") or {}
    expected_blocks = {
        "modis_aqua": {"rows": 528, "columns": 1044},
        "pace_oci": {"rows": 512, "columns": 1024},
        "seawifs": {"rows": 512, "columns": 1024},
        "viirs_noaa20": {"rows": 528, "columns": 1044},
        "viirs_noaa21": {"rows": 512, "columns": 1024},
        "viirs_snpp": {"rows": 528, "columns": 1044},
    }
    if any(blocks.get(sensor) != block for sensor, block in expected_blocks.items()):
        raise CompleteCovariateError("satellite native block schedule drift")
    if blocks.get("scientific_grid_or_cell_aggregation_allowed") is not False:
        raise CompleteCovariateError("satellite grid aggregation is forbidden")
    climatology = payload.get("modis_climatology") or {}
    if (
        climatology.get("native_grid_shape") != [4320, 8640]
        or climatology.get("processing_block") != {"rows": 528, "columns": 1044}
        or climatology.get("hdf5_storage_chunk") != [1, 88, 174, 9]
        or int(climatology.get("minimum_valid_years_per_primitive", -1)) != 3
        or climatology.get("median_artifact_dtype") != "float32"
        or climatology.get("count_artifact_dtype") != "uint8"
    ):
        raise CompleteCovariateError("satellite climatology storage contract drift")
    selection = payload.get("r11_sample_selection") or {}
    if (
        int(selection.get("sample_query_batch_rows", -1)) != 4096
        or float(selection.get("exact_month_radius_km", -1.0)) != 100.0
        or float(selection.get("climatology_radius_km", -1.0)) != 300.0
        or int(selection.get("invalid_coordinate_rows_expected", -1)) != 107
        or selection.get("after_2025_12_source_read_forbidden") is not True
        or selection.get("preserve_r11_sample_order") is not True
    ):
        raise CompleteCovariateError("satellite sample-selection contract drift")
    safety = payload.get("safety") or {}
    forbidden = (
        "target_values_may_be_read",
        "formal_test_values_may_be_read",
        "training_allowed",
        "e16_allowed",
        "e23_allowed",
        "global_glorys_allowed",
    )
    if any(safety.get(name) is not False for name in forbidden):
        raise CompleteCovariateError("satellite materialization safety gate drift")
    payload["complete_covariate"] = parent
    return payload


@dataclass(frozen=True)
class MedianIqrAlignment:
    """One frozen robust affine map in deployed feature space."""

    source_median: float
    source_iqr: float
    reference_median: float
    reference_iqr: float
    paired_cells: int


@dataclass(frozen=True)
class CandidateSelection:
    """Stable result of a native-cell candidate selection."""

    index: int
    distance_km: float


@dataclass(frozen=True)
class BlockCandidateSelection:
    """Nearest complete native-cell candidates for a query batch."""

    native_rows: np.ndarray
    native_columns: np.ndarray
    block_flat_indices: np.ndarray
    distances_km: np.ndarray


@dataclass(frozen=True)
class SatelliteParent:
    """One hash-bound monthly parent admitted by the r5 source contract."""

    relative_path: str
    source_id: str
    sensor: str
    product: str
    month: str
    byte_count: int
    sha256: str
    primary_dataset: str
    primary_shape: tuple[int, ...]
    grid_signature: str
    unit_conversion_factor: float
    audited_wavelengths_nm: tuple[int, ...]


@dataclass(frozen=True)
class SatelliteMonthBundle:
    """Complete raw optical parents for one sensor and calendar month."""

    sensor: str
    month: str
    grid_shape: tuple[int, int]
    chlorophyll: SatelliteParent
    kd: SatelliteParent
    rrs: tuple[SatelliteParent, ...]
    source_rrs_wavelengths_nm: tuple[int, ...]
    par: SatelliteParent | None

    @property
    def optical_parents(self) -> tuple[SatelliteParent, ...]:
        return (self.chlorophyll, self.kd, *self.rrs)


PRIMITIVE_NAMES = (
    "log_chlorophyll_surface",
    "log_rrs_412_surface",
    "log_rrs_443_surface",
    "log_rrs_488_surface",
    "log_rrs_531_surface",
    "log_rrs_547_surface",
    "log_rrs_555_surface",
    "log_rrs_667_surface",
    "log_kd490_surface",
)

RAW_OPTICAL_NAMES = (
    "chlorophyll_surface",
    "rrs_412_surface",
    "rrs_443_surface",
    "rrs_488_surface",
    "rrs_531_surface",
    "rrs_547_surface",
    "rrs_555_surface",
    "rrs_667_surface",
    "kd490_surface",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise CompleteCovariateError(
                        f"satellite JSONL row is not an object: {path.name}:{line_number}"
                    )
                rows.append(payload)
    except (OSError, json.JSONDecodeError) as exc:
        raise CompleteCovariateError(
            f"invalid satellite authority JSONL: {path.name}"
        ) from exc
    return rows


def _month_from_structure_row(row: Mapping[str, Any]) -> str:
    start = str(row.get("period_start", ""))
    end = str(row.get("period_end", ""))
    if (
        len(start) != 8
        or len(end) != 8
        or not start.isdigit()
        or not end.isdigit()
        or start[:6] != end[:6]
    ):
        raise CompleteCovariateError("satellite parent is not one calendar month")
    month = f"{start[:4]}-{start[4:6]}"
    source_month_is_allowed(month)
    return month


def _source_role(source_id: str) -> tuple[str, str]:
    sensors = (
        "modis_aqua",
        "pace_oci",
        "seawifs",
        "viirs_noaa20",
        "viirs_noaa21",
        "viirs_snpp",
    )
    sensor = next((name for name in sensors if source_id.startswith(name)), None)
    if sensor is None:
        raise CompleteCovariateError("unrecognized authorized satellite sensor")
    product_tokens = {
        "_l3m_chl_": "chlorophyll_surface",
        "_l3m_kd_": "kd490_surface",
        "_l3m_par_": "par_surface",
        "_l3m_rrs_": "rrs_surface",
    }
    product = next(
        (name for token, name in product_tokens.items() if token in source_id),
        None,
    )
    if product is None:
        raise CompleteCovariateError("unrecognized authorized satellite product")
    return sensor, product


def _parse_primary_shape(value: Any) -> tuple[int, ...]:
    try:
        parsed = json.loads(str(value))
        shape = tuple(int(item) for item in parsed)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise CompleteCovariateError("invalid satellite primary shape") from exc
    if len(shape) not in {2, 3} or shape[:2] not in {
        (4320, 8640),
        (2160, 4320),
    }:
        raise CompleteCovariateError("unexpected satellite native grid shape")
    return shape


def load_satellite_catalog(
    config: Mapping[str, Any],
    *,
    structure_path: Path,
    coordinate_path: Path,
    value_path: Path,
) -> tuple[list[SatelliteParent], dict[str, Any]]:
    """Join the already hash-verified structure, coordinate, and value audits."""

    satellite = config.get("satellite") or {}
    authorized = set(map(str, satellite.get("authorized_source_ids", [])))
    contract = satellite.get("eligible_parent_contract") or {}
    if not authorized or set(contract.get("per_source") or {}) != authorized:
        raise CompleteCovariateError("satellite catalog contract is incomplete")

    structure_rows = _read_jsonl(structure_path)
    coordinate_rows = _read_jsonl(coordinate_path)
    value_rows = _read_jsonl(value_path)
    coordinates: dict[str, dict[str, Any]] = {}
    for row in coordinate_rows:
        relative = str(row.get("relative_path", "")).replace("\\", "/")
        if relative in coordinates:
            raise CompleteCovariateError("duplicate satellite coordinate record")
        coordinates[relative] = row
    values: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in value_rows:
        relative = str(row.get("relative_path", "")).replace("\\", "/")
        values[relative].append(row)

    records: list[SatelliteParent] = []
    counts: Counter[str] = Counter()
    byte_counts: Counter[str] = Counter()
    seen: set[str] = set()
    cutoff_excluded = 0
    for structure in structure_rows:
        source_id = str(structure.get("source_id", ""))
        if source_id not in authorized:
            continue
        month = _month_from_structure_row(structure)
        if not source_month_is_allowed(month):
            cutoff_excluded += 1
            continue
        relative = str(structure.get("relative_path", "")).replace("\\", "/")
        if not relative.startswith("satellite/") or relative in seen:
            raise CompleteCovariateError("invalid or duplicate satellite parent path")
        seen.add(relative)
        coordinate = coordinates.get(relative)
        band_values = values.get(relative)
        if coordinate is None or not band_values:
            raise CompleteCovariateError("satellite parent is absent from a bound audit")
        byte_count = int(structure.get("bytes", -1))
        sha256 = str(structure.get("sha256", ""))
        primary_dataset = str(structure.get("primary_dataset", ""))
        if (
            coordinate.get("source_id") != source_id
            or coordinate.get("parent_sha256") != sha256
            or int(coordinate.get("parent_bytes", -1)) != byte_count
            or coordinate.get("primary_dataset") != primary_dataset
        ):
            raise CompleteCovariateError(
                "satellite structure/coordinate authority mismatch"
            )
        wavelengths: list[int] = []
        for value in band_values:
            if (
                value.get("source_id") != source_id
                or value.get("parent_sha256") != sha256
                or int(value.get("parent_bytes", -1)) != byte_count
                or value.get("primary_dataset") != primary_dataset
            ):
                raise CompleteCovariateError(
                    "satellite structure/value authority mismatch"
                )
            wavelength = value.get("wavelength_nm")
            if wavelength is not None:
                wavelengths.append(int(wavelength))
        if len(wavelengths) != len(set(wavelengths)):
            raise CompleteCovariateError("duplicate satellite wavelength audit row")
        sensor, product = _source_role(source_id)
        shape = _parse_primary_shape(structure.get("primary_shape"))
        expected_band_rows = shape[2] if len(shape) == 3 else 1
        if len(band_values) != expected_band_rows:
            raise CompleteCovariateError("satellite audited band count mismatch")
        if len(shape) == 3 and len(wavelengths) != shape[2]:
            raise CompleteCovariateError("satellite wavelength count mismatch")
        if product == "rrs_surface" and len(shape) == 2:
            prefix = "Rrs_"
            encoded_wavelength = primary_dataset.removeprefix(prefix)
            if (
                not primary_dataset.startswith(prefix)
                or not encoded_wavelength.isdigit()
            ):
                raise CompleteCovariateError(
                    "2-D satellite Rrs primary dataset lacks a wavelength"
                )
            dataset_wavelength = int(encoded_wavelength)
            if wavelengths and wavelengths != [dataset_wavelength]:
                raise CompleteCovariateError(
                    "satellite Rrs dataset/value wavelength mismatch"
                )
            wavelengths = [dataset_wavelength]
        record = SatelliteParent(
            relative_path=relative,
            source_id=source_id,
            sensor=sensor,
            product=product,
            month=month,
            byte_count=byte_count,
            sha256=sha256,
            primary_dataset=primary_dataset,
            primary_shape=shape,
            grid_signature=str(coordinate.get("grid_signature", "")),
            unit_conversion_factor=float(
                coordinate.get("unit_conversion_factor", 1.0)
            ),
            audited_wavelengths_nm=tuple(sorted(wavelengths)),
        )
        records.append(record)
        counts[source_id] += 1
        byte_counts[source_id] += byte_count

    expected_per_source = contract["per_source"]
    for source_id in sorted(authorized):
        expected = expected_per_source[source_id]
        if counts[source_id] != int(expected["files"]):
            raise CompleteCovariateError(
                f"satellite source file count drift: {source_id}"
            )
        if byte_counts[source_id] != int(expected["bytes"]):
            raise CompleteCovariateError(
                f"satellite source byte count drift: {source_id}"
            )
    expected_files = int(contract["expected_files_through_cutoff"])
    expected_bytes = int(contract["expected_bytes_through_cutoff"])
    if len(records) != expected_files or sum(item.byte_count for item in records) != (
        expected_bytes
    ):
        raise CompleteCovariateError("aggregate satellite catalog accounting drift")
    records.sort(key=lambda item: (item.month, item.sensor, item.relative_path))
    report = {
        "source_records": len(authorized),
        "files": len(records),
        "bytes": expected_bytes,
        "cutoff_excluded_files": cutoff_excluded,
        "first_month": min(item.month for item in records),
        "last_month": max(item.month for item in records),
        "per_source_files": dict(sorted(counts.items())),
        "per_source_bytes": dict(sorted(byte_counts.items())),
    }
    return records, report


def build_month_bundles(
    records: Sequence[SatelliteParent],
    complete_covariate_config: Mapping[str, Any],
) -> tuple[dict[tuple[str, str], SatelliteMonthBundle], dict[str, Any]]:
    """Build complete sensor-month optical bundles without opening parents."""

    grouped: dict[tuple[str, str], dict[str, list[SatelliteParent]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        grouped[(record.sensor, record.month)][record.product].append(record)
    sensor_wavelengths = (
        (complete_covariate_config.get("satellite") or {}).get(
            "sensor_rrs_wavelengths_nm"
        )
        or {}
    )
    bundles: dict[tuple[str, str], SatelliteMonthBundle] = {}
    incomplete: Counter[str] = Counter()
    par_months: Counter[str] = Counter()
    for key, products in sorted(grouped.items()):
        sensor, month = key
        chlorophyll = products.get("chlorophyll_surface", [])
        kd = products.get("kd490_surface", [])
        rrs = products.get("rrs_surface", [])
        par = products.get("par_surface", [])
        if len(chlorophyll) != 1 or len(kd) != 1:
            incomplete[sensor] += 1
            continue
        if len(par) > 1 or (par and sensor not in {"modis_aqua", "seawifs"}):
            raise CompleteCovariateError("unexpected satellite PAR parent set")
        shapes = {
            tuple(parent.primary_shape[:2]) for parent in (*chlorophyll, *kd, *rrs)
        }
        if len(shapes) != 1:
            raise CompleteCovariateError("satellite bundle native grids disagree")
        grid_signatures = {
            parent.grid_signature for parent in (*chlorophyll, *kd, *rrs)
        }
        if len(grid_signatures) != 1 or not next(iter(grid_signatures)):
            raise CompleteCovariateError("satellite bundle grid signatures disagree")
        if sensor == "pace_oci":
            if len(rrs) != 1 or len(rrs[0].primary_shape) != 3:
                incomplete[sensor] += 1
                continue
            source_rrs_wavelengths = rrs[0].audited_wavelengths_nm
            if len(kd[0].primary_shape) != 3 or 490 not in kd[0].audited_wavelengths_nm:
                raise CompleteCovariateError("PACE Kd wavelength authority drift")
        else:
            expected_wavelengths = tuple(int(item) for item in sensor_wavelengths[sensor])
            observed_wavelengths = tuple(
                sorted(
                    wavelength
                    for parent in rrs
                    for wavelength in parent.audited_wavelengths_nm
                )
            )
            if observed_wavelengths != expected_wavelengths or any(
                len(parent.primary_shape) != 2 for parent in rrs
            ):
                incomplete[sensor] += 1
                continue
            source_rrs_wavelengths = observed_wavelengths
            rrs = sorted(rrs, key=lambda parent: parent.audited_wavelengths_nm[0])
        if not rrs:
            incomplete[sensor] += 1
            continue
        bundles[key] = SatelliteMonthBundle(
            sensor=sensor,
            month=month,
            grid_shape=next(iter(shapes)),
            chlorophyll=chlorophyll[0],
            kd=kd[0],
            rrs=tuple(rrs),
            source_rrs_wavelengths_nm=tuple(source_rrs_wavelengths),
            par=par[0] if par else None,
        )
        if par:
            par_months[sensor] += 1
    if incomplete:
        raise CompleteCovariateError(
            f"incomplete satellite sensor-month bundles: {dict(incomplete)}"
        )
    report = {
        "optical_bundles": len(bundles),
        "optical_months_by_sensor": dict(
            sorted(Counter(sensor for sensor, _ in bundles).items())
        ),
        "par_months_by_sensor": dict(sorted(par_months.items())),
    }
    return bundles, report


def _safe_public_parent(root: Path, relative_path: str) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute():
        raise CompleteCovariateError("absolute satellite parent path is forbidden")
    root_resolved = root.resolve()
    resolved = (root_resolved / relative).resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise CompleteCovariateError(
            "satellite parent path escapes the public root"
        ) from exc
    return resolved


def verify_satellite_parent(
    parent: SatelliteParent,
    public_root: Path,
    *,
    hash_chunk_bytes: int = 16 * 1024 * 1024,
) -> Path:
    """Rehash one parent immediately before its first stage-local use."""

    path = _safe_public_parent(public_root, parent.relative_path)
    if not path.is_file() or path.stat().st_size != parent.byte_count:
        raise CompleteCovariateError("satellite parent size or existence drift")
    if sha256_path(path, chunk_bytes=hash_chunk_bytes) != parent.sha256:
        raise CompleteCovariateError("satellite parent SHA-256 mismatch")
    return path


def read_satellite_grid_coordinates(
    parent: SatelliteParent,
    public_root: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Read the audited native latitude and longitude centre arrays."""

    path = _safe_public_parent(public_root, parent.relative_path)
    with h5py.File(path, "r") as handle:
        if "lat" not in handle or "lon" not in handle:
            raise CompleteCovariateError("satellite native coordinates disappeared")
        latitude = np.asarray(handle["lat"][:], dtype=np.float64)
        longitude = np.asarray(handle["lon"][:], dtype=np.float64)
    if latitude.shape != (parent.primary_shape[0],) or longitude.shape != (
        parent.primary_shape[1],
    ):
        raise CompleteCovariateError("satellite native coordinate shape drift")
    if (
        not np.all(np.isfinite(latitude))
        or not np.all(np.isfinite(longitude))
        or not np.all(np.diff(latitude) < 0.0)
        or not np.all(np.diff(longitude) > 0.0)
        or latitude[0] > 90.0
        or latitude[-1] < -90.0
        or longitude[0] < -180.0
        or longitude[-1] > 180.0
    ):
        raise CompleteCovariateError("satellite native coordinate values drifted")
    return latitude, longitude


def satellite_climatology_block_sha256(
    arrays: Mapping[str, np.ndarray],
) -> str:
    """Hash named climatology block arrays in a stable dtype/shape encoding."""

    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(np.asarray(arrays[name]))
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
        digest.update(b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _scalar_attribute(dataset: h5py.Dataset, name: str, default: Any) -> Any:
    value = dataset.attrs.get(name, default)
    array = np.asarray(value)
    if array.size != 1:
        raise CompleteCovariateError(f"satellite {name} attribute is not scalar")
    return array.reshape(-1)[0].item()


def _read_decoded_window(
    parent: SatelliteParent,
    public_root: Path,
    row_slice: slice,
    column_slice: slice,
    *,
    band_index: int | None = None,
) -> np.ndarray:
    path = _safe_public_parent(public_root, parent.relative_path)
    with h5py.File(path, "r") as handle:
        if parent.primary_dataset not in handle:
            raise CompleteCovariateError("satellite primary dataset disappeared")
        dataset = handle[parent.primary_dataset]
        if tuple(dataset.shape) != parent.primary_shape:
            raise CompleteCovariateError("satellite primary dataset shape drift")
        if dataset.ndim == 2:
            if band_index is not None:
                raise CompleteCovariateError("2D satellite parent received a band index")
            stored = dataset[row_slice, column_slice]
        elif dataset.ndim == 3:
            if band_index is None or not 0 <= band_index < dataset.shape[2]:
                raise CompleteCovariateError("3D satellite band index is invalid")
            stored = dataset[row_slice, column_slice, band_index]
        else:
            raise CompleteCovariateError("satellite primary dataset rank drift")
        return decode_provider_values(
            stored,
            fill_value=_scalar_attribute(dataset, "_FillValue", None),
            valid_minimum=_scalar_attribute(dataset, "valid_min", None),
            valid_maximum=_scalar_attribute(dataset, "valid_max", None),
            scale_factor=float(_scalar_attribute(dataset, "scale_factor", 1.0)),
            add_offset=float(_scalar_attribute(dataset, "add_offset", 0.0)),
            unit_conversion_factor=parent.unit_conversion_factor,
        )


def read_optical_bundle_window(
    bundle: SatelliteMonthBundle,
    public_root: Path,
    row_slice: slice,
    column_slice: slice,
    *,
    canonical_wavelengths_nm: Sequence[int] = (412, 443, 488, 531, 547, 555, 667),
    epsilon: float = 1.0e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Read one native window and return raw and deployed primitive arrays."""

    chlorophyll = _read_decoded_window(
        bundle.chlorophyll, public_root, row_slice, column_slice
    )
    if len(bundle.kd.primary_shape) == 3:
        kd_index = bundle.kd.audited_wavelengths_nm.index(490)
        kd = _read_decoded_window(
            bundle.kd,
            public_root,
            row_slice,
            column_slice,
            band_index=kd_index,
        )
    else:
        kd = _read_decoded_window(bundle.kd, public_root, row_slice, column_slice)

    source_wavelengths = np.asarray(
        bundle.source_rrs_wavelengths_nm, dtype=np.float64
    )
    target_wavelengths = np.asarray(canonical_wavelengths_nm, dtype=np.float64)
    required_indices: set[int] = set()
    for wavelength in target_wavelengths:
        right = int(np.searchsorted(source_wavelengths, wavelength, side="left"))
        if right < len(source_wavelengths) and source_wavelengths[right] == wavelength:
            required_indices.add(right)
        else:
            if right == 0 or right == len(source_wavelengths):
                raise CompleteCovariateError("spectral extrapolation is forbidden")
            required_indices.update((right - 1, right))
    selected_indices = sorted(required_indices)
    selected_wavelengths = source_wavelengths[selected_indices]
    source_rrs: list[np.ndarray] = []
    if len(bundle.rrs) == 1 and len(bundle.rrs[0].primary_shape) == 3:
        parent = bundle.rrs[0]
        for band_index in selected_indices:
            source_rrs.append(
                _read_decoded_window(
                    parent,
                    public_root,
                    row_slice,
                    column_slice,
                    band_index=band_index,
                )
            )
    else:
        source_rrs.extend(
            _read_decoded_window(
                bundle.rrs[index], public_root, row_slice, column_slice
            )
            for index in selected_indices
        )
    rrs_stack = np.stack(source_rrs, axis=-1)
    canonical_rrs = interpolate_spectrum_within_hull(
        selected_wavelengths,
        rrs_stack,
        canonical_wavelengths_nm,
    )
    raw = np.concatenate(
        [chlorophyll[..., None], canonical_rrs, kd[..., None]], axis=-1
    )
    deployed = positive_log(raw, epsilon=epsilon)
    if raw.shape[-1] != len(RAW_OPTICAL_NAMES) or deployed.shape[-1] != len(
        PRIMITIVE_NAMES
    ):
        raise CompleteCovariateError("satellite optical primitive count drift")
    return raw, deployed


def read_par_window(
    bundle: SatelliteMonthBundle,
    public_root: Path,
    row_slice: slice,
    column_slice: slice,
) -> tuple[np.ndarray, np.ndarray]:
    """Read PAR independently from the complete optical bundle."""

    if bundle.par is None:
        raise CompleteCovariateError("satellite bundle has no PAR parent")
    raw = _read_decoded_window(bundle.par, public_root, row_slice, column_slice)
    return raw, par_log1p(raw)


def one_degree_lattice_native_indices(
    grid_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Map the global 1-degree half-cell lattice to nearest native cells."""

    latitude_count, longitude_count = map(int, grid_shape)
    if (latitude_count, longitude_count) not in {
        (4320, 8640),
        (2160, 4320),
    }:
        raise CompleteCovariateError("unexpected satellite lattice source grid")
    latitude_cells_per_degree = latitude_count // 180
    longitude_cells_per_degree = longitude_count // 360
    if (
        latitude_cells_per_degree * 180 != latitude_count
        or longitude_cells_per_degree * 360 != longitude_count
        or latitude_cells_per_degree % 2
        or longitude_cells_per_degree % 2
    ):
        raise CompleteCovariateError("satellite grid cannot map half-cell ties exactly")
    ascending_latitude_indices = (
        latitude_cells_per_degree // 2
        + np.arange(180, dtype=np.int64) * latitude_cells_per_degree
    )
    rows = latitude_count - 1 - ascending_latitude_indices
    columns = (
        longitude_cells_per_degree // 2
        + np.arange(360, dtype=np.int64) * longitude_cells_per_degree
    )
    if np.any(rows < 0) or np.any(columns < 0):
        raise CompleteCovariateError("one-degree lattice mapping is incomplete")
    return rows, columns


def extract_one_degree_lattice(
    bundle: SatelliteMonthBundle,
    public_root: Path,
    *,
    block_rows: int,
    block_columns: int,
    include_par: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract only fixed lattice cells using lossless native-block scheduling."""

    if block_rows <= 0 or block_columns <= 0:
        raise CompleteCovariateError("satellite lattice block size is invalid")
    native_rows, native_columns = one_degree_lattice_native_indices(
        bundle.grid_shape
    )
    deployed = np.full((180, 360, len(PRIMITIVE_NAMES)), np.nan, dtype=np.float64)
    par = (
        np.full((180, 360), np.nan, dtype=np.float64)
        if include_par
        else None
    )
    for row_start in range(0, bundle.grid_shape[0], block_rows):
        row_stop = min(row_start + block_rows, bundle.grid_shape[0])
        lattice_row_indices = np.flatnonzero(
            (native_rows >= row_start) & (native_rows < row_stop)
        )
        if len(lattice_row_indices) == 0:
            continue
        local_rows = native_rows[lattice_row_indices] - row_start
        for column_start in range(0, bundle.grid_shape[1], block_columns):
            column_stop = min(column_start + block_columns, bundle.grid_shape[1])
            lattice_column_indices = np.flatnonzero(
                (native_columns >= column_start) & (native_columns < column_stop)
            )
            if len(lattice_column_indices) == 0:
                continue
            local_columns = native_columns[lattice_column_indices] - column_start
            _, block = read_optical_bundle_window(
                bundle,
                public_root,
                slice(row_start, row_stop),
                slice(column_start, column_stop),
            )
            deployed[np.ix_(lattice_row_indices, lattice_column_indices)] = (
                block[np.ix_(local_rows, local_columns)]
            )
            if include_par:
                if bundle.par is None or par is None:
                    raise CompleteCovariateError("requested lattice PAR is unavailable")
                _, par_block = read_par_window(
                    bundle,
                    public_root,
                    slice(row_start, row_stop),
                    slice(column_start, column_stop),
                )
                par[np.ix_(lattice_row_indices, lattice_column_indices)] = (
                    par_block[np.ix_(local_rows, local_columns)]
                )
    return deployed, par


def fit_multimonth_calibration(
    source_by_month: Mapping[str, np.ndarray],
    reference_by_month: Mapping[str, np.ndarray],
    *,
    expected_months: int,
    minimum_paired_cells: int = 10_000,
) -> tuple[MedianIqrAlignment, ...]:
    """Fit one affine map per primitive across the exact shared month set."""

    months = sorted(set(source_by_month) & set(reference_by_month))
    if (
        len(months) != expected_months
        or set(source_by_month) != set(reference_by_month)
    ):
        raise CompleteCovariateError("satellite calibration overlap-month drift")
    shapes = {
        np.asarray(values).shape
        for values in (*source_by_month.values(), *reference_by_month.values())
    }
    if shapes != {(180, 360, len(PRIMITIVE_NAMES))}:
        raise CompleteCovariateError("satellite calibration lattice shape drift")
    source = np.concatenate(
        [np.asarray(source_by_month[month], dtype=np.float64) for month in months],
        axis=0,
    )
    reference = np.concatenate(
        [np.asarray(reference_by_month[month], dtype=np.float64) for month in months],
        axis=0,
    )
    return tuple(
        fit_median_iqr_alignment(
            source[..., primitive].reshape(-1),
            reference[..., primitive].reshape(-1),
            minimum_paired_cells=minimum_paired_cells,
        )
        for primitive in range(len(PRIMITIVE_NAMES))
    )


def decode_provider_values(
    stored_values: Sequence[float] | np.ndarray,
    *,
    fill_value: float | int | None,
    valid_minimum: float | int | None,
    valid_maximum: float | int | None,
    scale_factor: float = 1.0,
    add_offset: float = 0.0,
    unit_conversion_factor: float = 1.0,
) -> np.ndarray:
    """Mask encoded fill/range violations before applying provider scaling."""

    stored = np.asarray(stored_values)
    if not np.issubdtype(stored.dtype, np.number):
        raise CompleteCovariateError("satellite stored values must be numeric")
    for label, value in {
        "scale_factor": scale_factor,
        "add_offset": add_offset,
        "unit_conversion_factor": unit_conversion_factor,
    }.items():
        if not np.isfinite(value):
            raise CompleteCovariateError(f"satellite {label} must be finite")
    if unit_conversion_factor == 0.0:
        raise CompleteCovariateError(
            "satellite unit conversion factor must be nonzero"
        )

    mask = ~np.isfinite(stored)
    if fill_value is not None:
        mask |= stored == fill_value
    if valid_minimum is not None:
        mask |= stored < valid_minimum
    if valid_maximum is not None:
        mask |= stored > valid_maximum
    decoded = (
        stored.astype(np.float64) * float(scale_factor) + float(add_offset)
    ) * float(unit_conversion_factor)
    decoded[mask] = np.nan
    return decoded


def positive_log(
    values: Sequence[float] | np.ndarray,
    *,
    epsilon: float = 1.0e-8,
) -> np.ndarray:
    """Apply the deployed strictly-positive logarithm without QC clipping."""

    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise CompleteCovariateError("satellite log epsilon must be positive")
    values_array = np.asarray(values, dtype=np.float64)
    result = np.full(values_array.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(values_array) & (values_array > 0.0)
    result[valid] = np.log(values_array[valid] + epsilon)
    return result


def inverse_positive_log(
    log_values: Sequence[float] | np.ndarray,
    *,
    epsilon: float = 1.0e-8,
) -> np.ndarray:
    """Apply the exact r5 raw-positive reconstruction without clipping."""

    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise CompleteCovariateError("satellite log epsilon must be positive")
    values = np.asarray(log_values, dtype=np.float64)
    result = np.full(values.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(values)
    result[valid] = np.exp(values[valid]) - epsilon
    return result


def valid_post_calibration_optical_bundle(
    log_values: Sequence[float] | np.ndarray,
    *,
    epsilon: float = 1.0e-8,
) -> np.ndarray:
    """Require calibrated deployed primitives to reconstruct as positive raw values."""

    values = np.asarray(log_values, dtype=np.float64)
    if values.ndim < 1 or values.shape[-1] != len(PRIMITIVE_NAMES):
        raise CompleteCovariateError(
            "satellite post-calibration optical bundle shape drift"
        )
    reconstructed = inverse_positive_log(values, epsilon=epsilon)
    return np.all(
        np.isfinite(values)
        & np.isfinite(reconstructed)
        & (reconstructed > 0.0),
        axis=-1,
    )


def par_log1p(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Transform nonnegative PAR independently from the optical bundle."""

    values_array = np.asarray(values, dtype=np.float64)
    result = np.full(values_array.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(values_array) & (values_array >= 0.0)
    result[valid] = np.log1p(values_array[valid])
    return result


def inverse_par_log1p(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Invert aligned PAR without clipping coefficients or values."""

    values_array = np.asarray(values, dtype=np.float64)
    result = np.full(values_array.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(values_array)
    result[valid] = np.expm1(values_array[valid])
    return result


def fit_median_iqr_alignment(
    source: Sequence[float] | np.ndarray,
    reference: Sequence[float] | np.ndarray,
    *,
    minimum_paired_cells: int = 10_000,
    minimum_source_iqr: float = 1.0e-12,
    percentile_method: str = "linear",
) -> MedianIqrAlignment:
    """Fit the frozen robust affine map on finite paired lattice cells."""

    source_array = np.asarray(source, dtype=np.float64)
    reference_array = np.asarray(reference, dtype=np.float64)
    if source_array.shape != reference_array.shape:
        raise CompleteCovariateError("satellite calibration arrays are misaligned")
    if minimum_paired_cells <= 0:
        raise CompleteCovariateError("minimum paired-cell count must be positive")
    if minimum_source_iqr <= 0.0 or not np.isfinite(minimum_source_iqr):
        raise CompleteCovariateError("minimum source IQR must be positive")
    if percentile_method != "linear":
        raise CompleteCovariateError("r5 percentile method must remain linear")

    paired = np.isfinite(source_array) & np.isfinite(reference_array)
    count = int(np.count_nonzero(paired))
    if count < minimum_paired_cells:
        raise CompleteCovariateError(
            "insufficient paired satellite calibration cells"
        )
    source_values = source_array[paired]
    reference_values = reference_array[paired]
    source_q25, source_median, source_q75 = np.percentile(
        source_values,
        [25.0, 50.0, 75.0],
        method=percentile_method,
    )
    reference_q25, reference_median, reference_q75 = np.percentile(
        reference_values,
        [25.0, 50.0, 75.0],
        method=percentile_method,
    )
    source_iqr = float(source_q75 - source_q25)
    reference_iqr = float(reference_q75 - reference_q25)
    if source_iqr < minimum_source_iqr or not np.isfinite(source_iqr):
        raise CompleteCovariateError("satellite source IQR is insufficient")
    if reference_iqr < minimum_source_iqr or not np.isfinite(reference_iqr):
        raise CompleteCovariateError("satellite reference IQR is insufficient")
    return MedianIqrAlignment(
        source_median=float(source_median),
        source_iqr=source_iqr,
        reference_median=float(reference_median),
        reference_iqr=reference_iqr,
        paired_cells=count,
    )


def apply_median_iqr_alignment(
    values: Sequence[float] | np.ndarray,
    alignment: MedianIqrAlignment,
) -> np.ndarray:
    """Apply an r5 affine map while preserving explicit missing values."""

    values_array = np.asarray(values, dtype=np.float64)
    result = np.full(values_array.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(values_array)
    result[valid] = alignment.reference_median + (
        values_array[valid] - alignment.source_median
    ) * alignment.reference_iqr / alignment.source_iqr
    return result


def median_iqr_alignment_from_payload(
    payload: Mapping[str, Any],
    *,
    minimum_paired_cells: int = 10_000,
) -> MedianIqrAlignment:
    """Reconstruct one calibration coefficient only from its exact schema."""

    expected = {
        "source_median",
        "source_iqr",
        "reference_median",
        "reference_iqr",
        "paired_cells",
    }
    if set(payload) != expected:
        raise CompleteCovariateError("satellite calibration coefficient schema drift")
    alignment = MedianIqrAlignment(
        source_median=float(payload["source_median"]),
        source_iqr=float(payload["source_iqr"]),
        reference_median=float(payload["reference_median"]),
        reference_iqr=float(payload["reference_iqr"]),
        paired_cells=int(payload["paired_cells"]),
    )
    if (
        not all(
            np.isfinite(value)
            for value in (
                alignment.source_median,
                alignment.source_iqr,
                alignment.reference_median,
                alignment.reference_iqr,
            )
        )
        or alignment.source_iqr <= 0.0
        or alignment.reference_iqr <= 0.0
        or alignment.paired_cells < minimum_paired_cells
    ):
        raise CompleteCovariateError("satellite calibration coefficient is invalid")
    return alignment


def apply_optical_sensor_calibration(
    deployed_primitives: np.ndarray,
    *,
    sensor: str,
    optical_calibrations: Mapping[str, Any],
    minimum_paired_cells: int = 10_000,
) -> np.ndarray:
    """Align nine deployed primitives to MODIS without clipping coefficients."""

    deployed = np.asarray(deployed_primitives, dtype=np.float64)
    if deployed.ndim < 1 or deployed.shape[-1] != len(PRIMITIVE_NAMES):
        raise CompleteCovariateError("satellite deployed primitive shape drift")
    if sensor == "modis_aqua":
        return deployed.copy()
    if sensor not in EXACT_MONTH_SENSOR_ORDER or sensor not in optical_calibrations:
        raise CompleteCovariateError("satellite optical calibration sensor drift")
    sensor_payload = optical_calibrations[sensor]
    if not isinstance(sensor_payload, Mapping):
        raise CompleteCovariateError("satellite optical calibration is invalid")
    primitive_payload = sensor_payload.get("primitives") or {}
    if set(primitive_payload) != set(PRIMITIVE_NAMES):
        raise CompleteCovariateError("satellite optical calibration primitive drift")
    aligned = np.full(deployed.shape, np.nan, dtype=np.float64)
    for primitive_index, primitive in enumerate(PRIMITIVE_NAMES):
        alignment = median_iqr_alignment_from_payload(
            primitive_payload[primitive],
            minimum_paired_cells=minimum_paired_cells,
        )
        aligned[..., primitive_index] = apply_median_iqr_alignment(
            deployed[..., primitive_index],
            alignment,
        )
    return aligned


def apply_par_sensor_calibration(
    deployed_par: np.ndarray,
    *,
    sensor: str,
    par_calibrations: Mapping[str, Any],
    minimum_paired_cells: int = 10_000,
) -> np.ndarray:
    """Align independent log1p PAR to MODIS without affecting optical QC."""

    deployed = np.asarray(deployed_par, dtype=np.float64)
    if sensor == "modis_aqua":
        return deployed.copy()
    if sensor != "seawifs" or set(par_calibrations) != {"seawifs"}:
        raise CompleteCovariateError("satellite PAR calibration sensor drift")
    sensor_payload = par_calibrations[sensor]
    if not isinstance(sensor_payload, Mapping):
        raise CompleteCovariateError("satellite PAR calibration is invalid")
    alignment = median_iqr_alignment_from_payload(
        sensor_payload.get("log1p_par_surface") or {},
        minimum_paired_cells=minimum_paired_cells,
    )
    return apply_median_iqr_alignment(deployed, alignment)


def great_circle_distance_km(
    latitude_a: Sequence[float] | np.ndarray,
    longitude_a: Sequence[float] | np.ndarray,
    latitude_b: Sequence[float] | np.ndarray,
    longitude_b: Sequence[float] | np.ndarray,
    *,
    earth_radius_km: float = EARTH_RADIUS_KM,
) -> np.ndarray:
    """Return exact great-circle arc distances with cyclic longitude."""

    if not np.isfinite(earth_radius_km) or earth_radius_km <= 0.0:
        raise CompleteCovariateError("satellite Earth radius must be positive")
    lat_a, lon_a, lat_b, lon_b = np.broadcast_arrays(
        np.asarray(latitude_a, dtype=np.float64),
        np.asarray(longitude_a, dtype=np.float64),
        np.asarray(latitude_b, dtype=np.float64),
        np.asarray(longitude_b, dtype=np.float64),
    )
    result = np.full(lat_a.shape, np.nan, dtype=np.float64)
    valid = (
        np.isfinite(lat_a)
        & np.isfinite(lon_a)
        & np.isfinite(lat_b)
        & np.isfinite(lon_b)
        & (np.abs(lat_a) <= 90.0)
        & (np.abs(lat_b) <= 90.0)
    )
    lat_a_rad = np.deg2rad(lat_a[valid])
    lat_b_rad = np.deg2rad(lat_b[valid])
    delta_lat = lat_b_rad - lat_a_rad
    delta_lon = np.deg2rad(
        ((lon_b[valid] - lon_a[valid] + 180.0) % 360.0) - 180.0
    )
    haversine = np.sin(delta_lat / 2.0) ** 2 + (
        np.cos(lat_a_rad)
        * np.cos(lat_b_rad)
        * np.sin(delta_lon / 2.0) ** 2
    )
    result[valid] = earth_radius_km * 2.0 * np.arcsin(
        np.sqrt(np.clip(haversine, 0.0, 1.0))
    )
    return result


def _unit_sphere_xyz(
    latitude: Sequence[float] | np.ndarray,
    longitude: Sequence[float] | np.ndarray,
) -> np.ndarray:
    latitude_array, longitude_array = np.broadcast_arrays(
        np.asarray(latitude, dtype=np.float64),
        np.asarray(longitude, dtype=np.float64),
    )
    latitude_rad = np.deg2rad(latitude_array)
    longitude_rad = np.deg2rad(longitude_array)
    cosine_latitude = np.cos(latitude_rad)
    return np.stack(
        (
            cosine_latitude * np.cos(longitude_rad),
            cosine_latitude * np.sin(longitude_rad),
            np.sin(latitude_rad),
        ),
        axis=-1,
    )


def nearest_native_cell_centres(
    query_latitude: Sequence[float] | np.ndarray,
    query_longitude: Sequence[float] | np.ndarray,
    grid_latitude: Sequence[float] | np.ndarray,
    grid_longitude: Sequence[float] | np.ndarray,
    *,
    coordinate_atol_degrees: float = 1.0e-10,
) -> BlockCandidateSelection:
    """Find exact nearest global-grid cell centres with deterministic ties."""

    query_latitude_array = np.asarray(query_latitude, dtype=np.float64)
    query_longitude_array = np.asarray(query_longitude, dtype=np.float64)
    latitude = np.asarray(grid_latitude, dtype=np.float64)
    longitude = np.asarray(grid_longitude, dtype=np.float64)
    if (
        query_latitude_array.ndim != 1
        or query_longitude_array.shape != query_latitude_array.shape
        or latitude.ndim != 1
        or longitude.ndim != 1
        or len(latitude) < 2
        or len(longitude) < 2
        or not np.all(np.isfinite(latitude))
        or not np.all(np.isfinite(longitude))
        or not np.all(np.diff(latitude) < 0.0)
        or not np.all(np.diff(longitude) > 0.0)
        or not np.isfinite(coordinate_atol_degrees)
        or coordinate_atol_degrees < 0.0
    ):
        raise CompleteCovariateError("satellite nearest-cell arrays are invalid")
    latitude_step = 180.0 / len(latitude)
    longitude_step = 360.0 / len(longitude)
    expected_latitude = 90.0 - (
        np.arange(len(latitude), dtype=np.float64) + 0.5
    ) * latitude_step
    expected_longitude = -180.0 + (
        np.arange(len(longitude), dtype=np.float64) + 0.5
    ) * longitude_step
    if (
        not np.allclose(
            latitude,
            expected_latitude,
            rtol=0.0,
            atol=coordinate_atol_degrees,
        )
        or not np.allclose(
            longitude,
            expected_longitude,
            rtol=0.0,
            atol=coordinate_atol_degrees,
        )
        or not np.allclose(
            -np.diff(latitude),
            latitude_step,
            rtol=0.0,
            atol=2.0 * coordinate_atol_degrees,
        )
        or not np.allclose(
            np.diff(longitude),
            longitude_step,
            rtol=0.0,
            atol=2.0 * coordinate_atol_degrees,
        )
    ):
        raise CompleteCovariateError("satellite nearest-cell grid is not regular")

    count = len(query_latitude_array)
    selected_rows = np.full(count, -1, dtype=np.int64)
    selected_columns = np.full(count, -1, dtype=np.int64)
    selected_flat = np.full(count, -1, dtype=np.int64)
    selected_distance = np.full(count, np.nan, dtype=np.float64)
    valid = (
        np.isfinite(query_latitude_array)
        & np.isfinite(query_longitude_array)
        & (np.abs(query_latitude_array) <= 90.0)
    )
    for query_index in np.flatnonzero(valid):
        query_lat = query_latitude_array[query_index]
        query_lon = query_longitude_array[query_index]
        ascending_latitude = latitude[::-1]
        right = int(np.searchsorted(ascending_latitude, query_lat, side="left"))
        ascending_candidates = np.unique(
            np.clip([right - 1, right], 0, len(latitude) - 1)
        )
        row_candidates = len(latitude) - 1 - ascending_candidates
        normalized_longitude = (
            (query_lon - longitude[0]) % 360.0
        ) + longitude[0]
        right_column = int(
            np.searchsorted(longitude, normalized_longitude, side="left")
        )
        column_candidates = np.unique(
            np.asarray([right_column - 1, right_column], dtype=np.int64)
            % len(longitude)
        )
        rows = np.repeat(row_candidates, len(column_candidates))
        columns = np.tile(column_candidates, len(row_candidates))
        distances = great_circle_distance_km(
            query_lat,
            query_lon,
            latitude[rows],
            longitude[columns],
        )
        order = np.lexsort((columns, rows, distances))
        selected = int(order[0])
        selected_rows[query_index] = rows[selected]
        selected_columns[query_index] = columns[selected]
        selected_flat[query_index] = rows[selected] * len(longitude) + columns[selected]
        selected_distance[query_index] = distances[selected]
    return BlockCandidateSelection(
        native_rows=selected_rows,
        native_columns=selected_columns,
        block_flat_indices=selected_flat,
        distances_km=selected_distance,
    )


def nearest_complete_block_candidates(
    query_latitude: Sequence[float] | np.ndarray,
    query_longitude: Sequence[float] | np.ndarray,
    block_latitude: Sequence[float] | np.ndarray,
    block_longitude: Sequence[float] | np.ndarray,
    complete_cells: np.ndarray,
    *,
    maximum_distance_km: float,
    native_row_offset: int = 0,
    native_column_offset: int = 0,
) -> BlockCandidateSelection:
    """Find exact great-circle nearest complete cells inside one native block."""

    query_latitude_array = np.asarray(query_latitude, dtype=np.float64)
    query_longitude_array = np.asarray(query_longitude, dtype=np.float64)
    latitude = np.asarray(block_latitude, dtype=np.float64)
    longitude = np.asarray(block_longitude, dtype=np.float64)
    complete = np.asarray(complete_cells, dtype=bool)
    if (
        query_latitude_array.ndim != 1
        or query_longitude_array.shape != query_latitude_array.shape
        or latitude.ndim != 1
        or longitude.ndim != 1
        or complete.shape != (len(latitude), len(longitude))
        or not np.isfinite(maximum_distance_km)
        or maximum_distance_km < 0.0
        or native_row_offset < 0
        or native_column_offset < 0
    ):
        raise CompleteCovariateError("satellite block-candidate inputs are invalid")
    count = len(query_latitude_array)
    selected_rows = np.full(count, -1, dtype=np.int64)
    selected_columns = np.full(count, -1, dtype=np.int64)
    selected_flat = np.full(count, -1, dtype=np.int64)
    selected_distance = np.full(count, np.nan, dtype=np.float64)
    complete_rows, complete_columns = np.nonzero(complete)
    if len(complete_rows) == 0 or count == 0:
        return BlockCandidateSelection(
            selected_rows,
            selected_columns,
            selected_flat,
            selected_distance,
        )
    if (
        not np.all(np.isfinite(latitude))
        or not np.all(np.isfinite(longitude))
        or not np.all(np.diff(latitude) < 0.0)
        or not np.all(np.diff(longitude) > 0.0)
    ):
        raise CompleteCovariateError("satellite block coordinates are invalid")
    try:
        from scipy.spatial import cKDTree
    except ModuleNotFoundError as exc:
        raise CompleteCovariateError(
            "SciPy is required for satellite block selection"
        ) from exc

    cell_latitude = latitude[complete_rows]
    cell_longitude = longitude[complete_columns]
    cell_xyz = _unit_sphere_xyz(cell_latitude, cell_longitude)
    tree = cKDTree(cell_xyz)
    valid_query = (
        np.isfinite(query_latitude_array)
        & np.isfinite(query_longitude_array)
        & (np.abs(query_latitude_array) <= 90.0)
    )
    query_indices = np.flatnonzero(valid_query)
    if len(query_indices) == 0:
        return BlockCandidateSelection(
            selected_rows,
            selected_columns,
            selected_flat,
            selected_distance,
        )
    query_xyz = _unit_sphere_xyz(
        query_latitude_array[query_indices],
        query_longitude_array[query_indices],
    )
    maximum_chord = 2.0 * np.sin(
        maximum_distance_km / (2.0 * EARTH_RADIUS_KM)
    )
    chord_distances, nearest_indices = tree.query(
        query_xyz,
        k=1,
        distance_upper_bound=maximum_chord + 1.0e-12,
    )
    for local_query, query_index in enumerate(query_indices):
        if not np.isfinite(chord_distances[local_query]):
            continue
        neighbours = tree.query_ball_point(
            query_xyz[local_query],
            r=min(
                maximum_chord + 1.0e-12,
                float(chord_distances[local_query]) + 1.0e-12,
            ),
        )
        if not neighbours:
            neighbours = [int(nearest_indices[local_query])]
        candidate_indices = np.asarray(neighbours, dtype=np.int64)
        candidate_distances = great_circle_distance_km(
            query_latitude_array[query_index],
            query_longitude_array[query_index],
            cell_latitude[candidate_indices],
            cell_longitude[candidate_indices],
        )
        within = candidate_distances <= maximum_distance_km + 1.0e-9
        if not np.any(within):
            continue
        candidate_indices = candidate_indices[within]
        candidate_distances = candidate_distances[within]
        minimum = float(np.min(candidate_distances))
        tied = np.isclose(candidate_distances, minimum, rtol=0.0, atol=1.0e-9)
        candidate_indices = candidate_indices[tied]
        candidate_distances = candidate_distances[tied]
        global_rows = complete_rows[candidate_indices] + native_row_offset
        global_columns = complete_columns[candidate_indices] + native_column_offset
        order = np.lexsort((global_columns, global_rows, candidate_distances))
        selected = int(order[0])
        cell_index = int(candidate_indices[selected])
        selected_rows[query_index] = global_rows[selected]
        selected_columns[query_index] = global_columns[selected]
        selected_flat[query_index] = (
            complete_rows[cell_index] * len(longitude) + complete_columns[cell_index]
        )
        selected_distance[query_index] = candidate_distances[selected]
    return BlockCandidateSelection(
        native_rows=selected_rows,
        native_columns=selected_columns,
        block_flat_indices=selected_flat,
        distances_km=selected_distance,
    )


def native_blocks_covering_spherical_halo(
    query_latitude: Sequence[float] | np.ndarray,
    query_longitude: Sequence[float] | np.ndarray,
    nearest_cells: BlockCandidateSelection,
    grid_latitude: Sequence[float] | np.ndarray,
    grid_longitude: Sequence[float] | np.ndarray,
    *,
    maximum_distance_km: float,
    block_rows: int,
    block_columns: int,
) -> tuple[tuple[int, int], ...]:
    """Return every native block intersecting exact spherical-cap bounds."""

    query_latitude_array = np.asarray(query_latitude, dtype=np.float64)
    query_longitude_array = np.asarray(query_longitude, dtype=np.float64)
    latitude = np.asarray(grid_latitude, dtype=np.float64)
    longitude = np.asarray(grid_longitude, dtype=np.float64)
    count = len(query_latitude_array)
    if (
        query_latitude_array.ndim != 1
        or query_longitude_array.shape != query_latitude_array.shape
        or nearest_cells.native_rows.shape != (count,)
        or nearest_cells.native_columns.shape != (count,)
        or len(latitude) < 2
        or len(longitude) < 2
        or block_rows <= 0
        or block_columns <= 0
        or not np.isfinite(maximum_distance_km)
        or maximum_distance_km < 0.0
    ):
        raise CompleteCovariateError("satellite spherical-halo inputs are invalid")
    latitude_step = float(np.median(-np.diff(latitude)))
    longitude_step = float(np.median(np.diff(longitude)))
    if latitude_step <= 0.0 or longitude_step <= 0.0:
        raise CompleteCovariateError("satellite spherical-halo grid is invalid")
    angular_radius = maximum_distance_km / EARTH_RADIUS_KM
    latitude_halo = int(np.ceil(np.rad2deg(angular_radius) / latitude_step)) + 2
    column_block_count = (len(longitude) + block_columns - 1) // block_columns
    blocks: set[tuple[int, int]] = set()
    for query_index in range(count):
        native_row = int(nearest_cells.native_rows[query_index])
        native_column = int(nearest_cells.native_columns[query_index])
        query_lat = float(query_latitude_array[query_index])
        if (
            native_row < 0
            or native_column < 0
            or not np.isfinite(query_lat)
            or not np.isfinite(query_longitude_array[query_index])
        ):
            continue
        row_start = max(0, native_row - latitude_halo)
        row_stop = min(len(latitude) - 1, native_row + latitude_halo)
        row_blocks = range(row_start // block_rows, row_stop // block_rows + 1)
        if abs(query_lat) + np.rad2deg(angular_radius) >= 90.0:
            column_blocks = range(column_block_count)
        else:
            longitude_radius = np.arcsin(
                min(
                    1.0,
                    np.sin(angular_radius) / np.cos(np.deg2rad(query_lat)),
                )
            )
            column_halo = (
                int(np.ceil(np.rad2deg(longitude_radius) / longitude_step)) + 2
            )
            if 2 * column_halo + 1 >= len(longitude):
                column_blocks = range(column_block_count)
            else:
                column_blocks = sorted(
                    {
                        ((native_column + offset) % len(longitude)) // block_columns
                        for offset in range(-column_halo, column_halo + 1)
                    }
                )
        blocks.update(
            (row_block, column_block)
            for row_block in row_blocks
            for column_block in column_blocks
        )
    return tuple(sorted(blocks))


def select_native_candidate(
    distances_km: Sequence[float] | np.ndarray,
    sensor_ranks: Sequence[int] | np.ndarray,
    native_rows: Sequence[int] | np.ndarray,
    native_columns: Sequence[int] | np.ndarray,
    complete_bundle: Sequence[bool] | np.ndarray,
    *,
    maximum_distance_km: float,
) -> CandidateSelection | None:
    """Select by distance, frozen sensor rank, native row, then column."""

    distances = np.asarray(distances_km, dtype=np.float64)
    ranks = np.asarray(sensor_ranks, dtype=np.int64)
    rows = np.asarray(native_rows, dtype=np.int64)
    columns = np.asarray(native_columns, dtype=np.int64)
    complete = np.asarray(complete_bundle, dtype=bool)
    shapes = {item.shape for item in (distances, ranks, rows, columns, complete)}
    if len(shapes) != 1 or distances.ndim != 1:
        raise CompleteCovariateError("satellite candidate arrays are misaligned")
    if not np.isfinite(maximum_distance_km) or maximum_distance_km < 0.0:
        raise CompleteCovariateError("satellite candidate radius is invalid")
    eligible = (
        complete
        & np.isfinite(distances)
        & (distances >= 0.0)
        & (distances <= maximum_distance_km)
        & (ranks >= 0)
        & (rows >= 0)
        & (columns >= 0)
    )
    indices = np.flatnonzero(eligible)
    if len(indices) == 0:
        return None
    order = np.lexsort(
        (
            columns[indices],
            rows[indices],
            ranks[indices],
            distances[indices],
        )
    )
    selected = int(indices[int(order[0])])
    return CandidateSelection(selected, float(distances[selected]))


def native_cell_climatology(
    values_by_year: np.ndarray,
    *,
    minimum_valid_years: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-native-cell, per-primitive median and valid-year counts."""

    values = np.asarray(values_by_year, dtype=np.float64)
    if values.ndim < 2:
        raise CompleteCovariateError(
            "satellite climatology requires year and primitive axes"
        )
    if minimum_valid_years <= 0:
        raise CompleteCovariateError("minimum climatology years must be positive")
    counts = np.count_nonzero(np.isfinite(values), axis=0).astype(np.int16)
    medians = np.full(values.shape[1:], np.nan, dtype=np.float64)
    for primitive_index in range(values.shape[-1]):
        primitive = values[..., primitive_index]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="All-NaN slice encountered",
                category=RuntimeWarning,
            )
            primitive_median = np.nanmedian(primitive, axis=0)
        eligible = counts[..., primitive_index] >= minimum_valid_years
        medians[..., primitive_index][eligible] = primitive_median[eligible]
    complete = np.all(counts >= minimum_valid_years, axis=-1)
    source_year_count = np.min(counts, axis=-1).astype(np.int16)
    medians[~np.broadcast_to(complete[..., None], medians.shape)] = np.nan
    return medians, counts, source_year_count


def source_month_is_allowed(month: str, *, cutoff: str = SOURCE_CUTOFF_MONTH) -> bool:
    """Apply the exact YYYY-MM source cutoff without opening a parent file."""

    def parse(value: str) -> tuple[int, int]:
        parts = value.split("-")
        if len(parts) != 2 or not all(part.isdigit() for part in parts):
            raise CompleteCovariateError("satellite month must be YYYY-MM")
        year, calendar_month = map(int, parts)
        if year < 1 or not 1 <= calendar_month <= 12:
            raise CompleteCovariateError("satellite month must be YYYY-MM")
        return year, calendar_month

    return parse(month) <= parse(cutoff)

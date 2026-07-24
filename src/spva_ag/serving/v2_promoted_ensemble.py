"""Hash-bound serving loader for the promoted SPVA-Ag v2 ensemble."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from spva_ag.models.v2_promoted_architecture import build_promoted_v2_model
from spva_ag.training.dataset import SPVAAgServingView
from spva_ag.training.transforms import TrainFoldStandardizer, inverse_log_predictions


SHA256 = re.compile(r"[0-9a-f]{64}")
PROMOTED_STATUS = "promoted_v2_integration_candidate"
PROMOTED_ARCHITECTURE = "auxiliary_residual_moe"
PROMOTED_COMBINATION = "median_log"


class PromotedEnsembleError(RuntimeError):
    """Raised when a promoted model package or serving input drifts."""


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mapping(path: Path, *, yaml_file: bool) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
        payload = yaml.safe_load(text) if yaml_file else json.loads(text)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise PromotedEnsembleError(f"invalid promoted artifact: {path.name}") from exc
    if not isinstance(payload, dict):
        raise PromotedEnsembleError(f"promoted artifact is not a mapping: {path.name}")
    return payload


def _sha(value: object, label: str) -> str:
    resolved = str(value).strip().lower()
    if not SHA256.fullmatch(resolved):
        raise PromotedEnsembleError(f"invalid {label} SHA-256")
    return resolved


def _standardizer(payload: Mapping[str, object], label: str) -> TrainFoldStandardizer:
    try:
        medians = np.asarray(payload["median"], dtype=float)
        means = np.asarray(payload["mean"], dtype=float)
        scales = np.asarray(payload["scale"], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise PromotedEnsembleError(f"invalid {label} normalization") from exc
    if (
        medians.ndim != 1
        or means.shape != medians.shape
        or scales.shape != medians.shape
        or not np.all(np.isfinite(medians))
        or not np.all(np.isfinite(means))
        or not np.all(np.isfinite(scales) & (scales > 0.0))
    ):
        raise PromotedEnsembleError(f"invalid {label} normalization statistics")
    return TrainFoldStandardizer(medians=medians, means=means, scales=scales)


def _resolved_device(name: str) -> torch.device:
    requested = str(name).strip().lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise PromotedEnsembleError("CUDA was requested but is unavailable")
    return device


def _derived_predictors(
    view: SPVAAgServingView,
    requested_features: Sequence[str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    requested = tuple(str(item) for item in requested_features)
    if len(requested) != len(set(requested)):
        raise PromotedEnsembleError("derived predictor names are not unique")
    raw = np.asarray(view.dynamic, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[0] != len(view.samples):
        raise PromotedEnsembleError("serving dynamic matrix is misaligned")
    feature_index = {name: index for index, name in enumerate(view.dynamic_features)}
    if len(feature_index) != len(view.dynamic_features):
        raise PromotedEnsembleError("serving dynamic feature names are not unique")

    def missing(names: Sequence[str]) -> np.ndarray:
        absent = [name for name in names if name not in feature_index]
        if absent:
            raise PromotedEnsembleError(f"serving feature(s) absent: {absent}")
        indices = [feature_index[name] for name in names]
        return np.any(~np.isfinite(raw[:, indices]), axis=1).astype(np.float32)

    satellite_features = tuple(
        name for name in view.dynamic_features if name.startswith("gated_")
    )
    if not satellite_features:
        raise PromotedEnsembleError("serving view has no gated satellite features")
    builders: dict[str, np.ndarray] = {
        "derived_depth_missing": missing(("depth_m", "log1p_depth")),
        "derived_hydrography_missing": missing(
            ("woa_temperature_gapfilled", "woa_salinity_gapfilled")
        ),
        "derived_biogeochemistry_missing": missing(
            (
                "woa_oxygen_gapfilled",
                "woa_aou_gapfilled",
                "woa_nitrate_gapfilled",
                "woa_phosphate_gapfilled",
                "woa_silicate_gapfilled",
            )
        ),
        "derived_satellite_missing": missing(satellite_features),
        "derived_dynamic_missing_fraction": np.mean(~np.isfinite(raw), axis=1).astype(
            np.float32
        ),
    }
    if "datetime_utc" not in view.samples:
        raise PromotedEnsembleError("datetime_utc is required by the promoted model")
    datetime = pd.to_datetime(view.samples["datetime_utc"], utc=True, errors="coerce")
    known = datetime.notna().to_numpy(dtype=bool)
    decimal_year = np.full(len(view.samples), np.nan, dtype=np.float32)
    if bool(known.any()):
        decimal_year[known] = (
            datetime.loc[known].dt.year.to_numpy(dtype=np.float32)
            + (datetime.loc[known].dt.dayofyear.to_numpy(dtype=np.float32) - 1.0)
            / 365.2425
        )
    builders["derived_decimal_year_tanh20"] = np.tanh(
        (decimal_year - 2005.0) / 20.0
    ).astype(np.float32)
    builders["derived_datetime_missing"] = (~known).astype(np.float32)

    unknown = sorted(set(requested) - set(builders))
    if unknown:
        raise PromotedEnsembleError(f"unsupported promoted derived feature(s): {unknown}")
    appended = np.column_stack([builders[name] for name in requested]).astype(np.float32)
    represented = np.concatenate([raw, appended], axis=1)
    features = (*tuple(view.dynamic_features), *requested)
    return represented, features


@dataclass
class _Member:
    seed: int
    model: torch.nn.Module
    checkpoint_sha256: str
    normalization_sha256: str


@dataclass
class SPVAAgV2PromotedEnsemble:
    """Loaded three-member ensemble with an immutable serving contract."""

    members: tuple[_Member, ...]
    dynamic_standardizer: TrainFoldStandardizer
    static_standardizer: TrainFoldStandardizer
    base_dynamic_features: tuple[str, ...]
    derived_predictor_features: tuple[str, ...]
    dynamic_features: tuple[str, ...]
    static_features: tuple[str, ...]
    wavelengths: np.ndarray
    prediction_log_clip: tuple[float, float]
    device: torch.device
    model_id: str

    def _represented(self, view: SPVAAgServingView) -> tuple[np.ndarray, np.ndarray]:
        if tuple(view.dynamic_features) != self.base_dynamic_features:
            raise PromotedEnsembleError("serving base dynamic feature order drifted")
        if tuple(view.static_features) != self.static_features:
            raise PromotedEnsembleError("serving static feature order drifted")
        if not np.array_equal(np.asarray(view.wavelengths), self.wavelengths):
            raise PromotedEnsembleError("serving wavelength coordinates drifted")
        represented, names = _derived_predictors(
            view, self.derived_predictor_features
        )
        if names != self.dynamic_features:
            raise PromotedEnsembleError("promoted dynamic feature order drifted")
        static = np.asarray(view.static, dtype=np.float32)
        if static.ndim != 2 or static.shape != (len(view.samples), len(self.static_features)):
            raise PromotedEnsembleError("serving static matrix is misaligned")
        return (
            self.dynamic_standardizer.transform(represented).astype(np.float32),
            self.static_standardizer.transform(static).astype(np.float32),
        )

    def predict_log(
        self,
        view: SPVAAgServingView,
        *,
        batch_size: int = 8192,
    ) -> np.ndarray:
        if batch_size <= 0:
            raise PromotedEnsembleError("batch_size must be positive")
        dynamic, static = self._represented(view)
        rows: list[np.ndarray] = []
        lower, upper = self.prediction_log_clip
        with torch.no_grad():
            for start in range(0, len(view.samples), int(batch_size)):
                stop = min(start + int(batch_size), len(view.samples))
                x_dynamic = torch.from_numpy(dynamic[start:stop]).to(self.device)
                x_static = torch.from_numpy(static[start:stop]).to(self.device)
                predictions = np.stack(
                    [
                        member.model(x_dynamic, x_static).detach().cpu().numpy()
                        for member in self.members
                    ],
                    axis=0,
                )
                if not np.all(np.isfinite(predictions)):
                    raise PromotedEnsembleError("promoted member prediction is nonfinite")
                rows.append(np.clip(np.median(predictions, axis=0), lower, upper))
        if not rows:
            return np.empty((0, len(self.wavelengths)), dtype=np.float32)
        return np.concatenate(rows, axis=0).astype(np.float32)

    def predict_member_log(
        self,
        view: SPVAAgServingView,
        *,
        batch_size: int = 8192,
    ) -> np.ndarray:
        """Return hash-bound member predictions for target-free QA only.

        The member axis follows the immutable registry order.  Each member is
        clipped with the same serving bounds as the promoted median so the
        median across axis zero reproduces :meth:`predict_log` while exposing
        ensemble disagreement without changing the deployed predictor.
        """

        if batch_size <= 0:
            raise PromotedEnsembleError("batch_size must be positive")
        dynamic, static = self._represented(view)
        output = np.empty(
            (len(self.members), len(view.samples), len(self.wavelengths)),
            dtype=np.float32,
        )
        lower, upper = self.prediction_log_clip
        with torch.no_grad():
            for start in range(0, len(view.samples), int(batch_size)):
                stop = min(start + int(batch_size), len(view.samples))
                x_dynamic = torch.from_numpy(dynamic[start:stop]).to(self.device)
                x_static = torch.from_numpy(static[start:stop]).to(self.device)
                for index, member in enumerate(self.members):
                    prediction = member.model(x_dynamic, x_static).detach().cpu().numpy()
                    if not np.all(np.isfinite(prediction)):
                        raise PromotedEnsembleError(
                            "promoted member prediction is nonfinite"
                        )
                    output[index, start:stop] = np.clip(prediction, lower, upper)
        return output

    def predict_member_linear(
        self,
        view: SPVAAgServingView,
        *,
        batch_size: int = 8192,
    ) -> np.ndarray:
        """Return member predictions on the positive linear concentration scale."""

        return inverse_log_predictions(
            self.predict_member_log(view, batch_size=batch_size)
        ).astype(np.float32)

    def predict_linear(
        self,
        view: SPVAAgServingView,
        *,
        batch_size: int = 8192,
    ) -> np.ndarray:
        return inverse_log_predictions(
            self.predict_log(view, batch_size=batch_size)
        ).astype(np.float32)


def load_spva_ag_v2_promoted_ensemble(
    run_root: str | Path,
    registry_path: str | Path,
    *,
    device: str = "auto",
) -> SPVAAgV2PromotedEnsemble:
    """Load only the exact hash-bound three-member formal refit package."""

    root = Path(run_root).resolve()
    registry_file = Path(registry_path).resolve()
    if not root.is_dir() or not registry_file.is_file():
        raise PromotedEnsembleError("promoted run root or registry is missing")
    registry = _mapping(registry_file, yaml_file=True)
    if registry.get("schema_version") != 1 or registry.get("status") != PROMOTED_STATUS:
        raise PromotedEnsembleError("promoted model registry status drifted")
    model_id = str(registry.get("model_id", ""))
    source_commit = str(registry.get("source_code_commit", ""))
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise PromotedEnsembleError("promoted source commit is invalid")

    layout = registry.get("artifact_layout")
    ensemble_contract = registry.get("ensemble")
    architecture_contract = registry.get("architecture")
    input_contract = registry.get("inputs")
    output_contract = registry.get("outputs")
    if not all(
        isinstance(item, dict)
        for item in (
            layout,
            ensemble_contract,
            architecture_contract,
            input_contract,
            output_contract,
        )
    ):
        raise PromotedEnsembleError("promoted registry sections are missing")

    ensemble_path = root / str(layout["ensemble_manifest"])
    if sha256_path(ensemble_path) != _sha(
        layout["formal_refit_ensemble_manifest_sha256"], "ensemble manifest"
    ):
        raise PromotedEnsembleError("formal ensemble manifest hash drifted")
    ensemble_manifest = _mapping(ensemble_path, yaml_file=False)
    if (
        ensemble_manifest.get("status") != "completed_architecture_formal_refit_ensemble"
        or ensemble_manifest.get("code_commit") != source_commit
        or ensemble_manifest.get("member_combination") != PROMOTED_COMBINATION
        or ensemble_contract.get("member_combination") != PROMOTED_COMBINATION
    ):
        raise PromotedEnsembleError("formal ensemble identity drifted")

    seeds = tuple(int(value) for value in ensemble_contract.get("seeds", ()))
    if seeds != (0, 19, 42):
        raise PromotedEnsembleError("promoted seed set drifted")
    registry_members = ensemble_contract.get("members")
    if not isinstance(registry_members, list) or [int(item["seed"]) for item in registry_members] != list(seeds):
        raise PromotedEnsembleError("promoted member registry drifted")

    expected_dynamic = tuple(str(value) for value in input_contract["dynamic_features"])
    derived = tuple(str(value) for value in input_contract["derived_predictor_features"])
    expected_static = tuple(str(value) for value in input_contract["static_features"])
    if not derived or expected_dynamic[-len(derived) :] != derived:
        raise PromotedEnsembleError("promoted derived-feature suffix drifted")
    base_dynamic = expected_dynamic[: -len(derived)]
    expected_wavelengths = np.arange(
        int(output_contract["wavelength_start_nm"]),
        int(output_contract["wavelength_end_nm"]) + 1,
        int(output_contract["wavelength_step_nm"]),
        dtype=np.int16,
    )
    if len(expected_wavelengths) != int(output_contract["wavelength_count"]):
        raise PromotedEnsembleError("promoted wavelength contract drifted")

    resolved = _resolved_device(device)
    members: list[_Member] = []
    normalization_signature: str | None = None
    dynamic_standardizer: TrainFoldStandardizer | None = None
    static_standardizer: TrainFoldStandardizer | None = None
    manifest_members = ensemble_manifest.get("members")
    if not isinstance(manifest_members, list):
        raise PromotedEnsembleError("formal ensemble members are absent")
    manifest_by_seed = {int(item["seed"]): item for item in manifest_members}
    for member_contract in registry_members:
        seed = int(member_contract["seed"])
        member_root = root / f"seed_{seed}"
        completed_path = member_root / "completed.json"
        checkpoint_path = member_root / "models" / "spva_ag_v1_state.pt"
        normalization_path = member_root / "models" / "normalization.json"
        expected_checkpoint = _sha(member_contract["checkpoint_sha256"], "checkpoint")
        expected_normalization = _sha(
            member_contract["normalization_sha256"], "normalization"
        )
        if (
            sha256_path(completed_path)
            != _sha(member_contract["member_manifest_sha256"], "member manifest")
            or sha256_path(checkpoint_path) != expected_checkpoint
            or sha256_path(normalization_path) != expected_normalization
        ):
            raise PromotedEnsembleError(f"promoted member {seed} artifact hash drifted")
        completed = _mapping(completed_path, yaml_file=False)
        manifest_member = manifest_by_seed.get(seed)
        if (
            completed.get("status") != "completed_architecture_formal_refit_member"
            or int(completed.get("seed", -1)) != seed
            or completed.get("code_commit") != source_commit
            or not isinstance(manifest_member, dict)
            or manifest_member.get("checkpoint_sha256") != expected_checkpoint
            or manifest_member.get("normalization_sha256") != expected_normalization
        ):
            raise PromotedEnsembleError(f"promoted member {seed} identity drifted")

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        normalization = _mapping(normalization_path, yaml_file=False)
        if (
            tuple(checkpoint.get("dynamic_features", ())) != expected_dynamic
            or tuple(normalization.get("dynamic_features", ())) != expected_dynamic
            or tuple(checkpoint.get("static_features", ())) != expected_static
            or tuple(normalization.get("static_features", ())) != expected_static
            or not np.array_equal(
                np.asarray(checkpoint.get("wavelengths", ()), dtype=np.int16),
                expected_wavelengths,
            )
        ):
            raise PromotedEnsembleError(f"promoted member {seed} feature contract drifted")
        architecture = checkpoint.get("architecture")
        if not isinstance(architecture, dict) or architecture.get("architecture_id") != PROMOTED_ARCHITECTURE:
            raise PromotedEnsembleError(f"promoted member {seed} architecture drifted")
        if architecture_contract.get("architecture_id") != PROMOTED_ARCHITECTURE:
            raise PromotedEnsembleError("registry architecture drifted")
        actual_parameters = architecture.get("parameters")
        required_parameters = architecture_contract.get("parameters")
        if not isinstance(actual_parameters, dict) or not isinstance(required_parameters, dict):
            raise PromotedEnsembleError("promoted architecture parameters are missing")
        if any(actual_parameters.get(key) != value for key, value in required_parameters.items()):
            raise PromotedEnsembleError(f"promoted member {seed} parameter drifted")
        model, _ = build_promoted_v2_model(
            PROMOTED_ARCHITECTURE,
            checkpoint.get("model_config", {}),
            actual_parameters,
        )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if sum(parameter.numel() for parameter in model.parameters()) != int(
            architecture_contract["trainable_parameters"]
        ):
            raise PromotedEnsembleError("promoted trainable-parameter count drifted")
        model = model.to(resolved).eval()
        signature = json.dumps(normalization, sort_keys=True, separators=(",", ":"))
        if normalization_signature is None:
            normalization_signature = signature
            dynamic_standardizer = _standardizer(normalization["dynamic"], "dynamic")
            static_standardizer = _standardizer(normalization["static"], "static")
        elif signature != normalization_signature:
            raise PromotedEnsembleError("member normalization payloads differ")
        members.append(
            _Member(
                seed=seed,
                model=model,
                checkpoint_sha256=expected_checkpoint,
                normalization_sha256=expected_normalization,
            )
        )

    clip = tuple(float(value) for value in ensemble_contract["prediction_log_clip"])
    if len(clip) != 2 or not np.isfinite(clip).all() or clip[0] >= clip[1]:
        raise PromotedEnsembleError("promoted prediction clip drifted")
    if dynamic_standardizer is None or static_standardizer is None:
        raise PromotedEnsembleError("promoted ensemble has no members")
    return SPVAAgV2PromotedEnsemble(
        members=tuple(members),
        dynamic_standardizer=dynamic_standardizer,
        static_standardizer=static_standardizer,
        base_dynamic_features=base_dynamic,
        derived_predictor_features=derived,
        dynamic_features=expected_dynamic,
        static_features=expected_static,
        wavelengths=expected_wavelengths,
        prediction_log_clip=(clip[0], clip[1]),
        device=resolved,
        model_id=model_id,
    )


__all__ = [
    "PromotedEnsembleError",
    "SPVAAgV2PromotedEnsemble",
    "load_spva_ag_v2_promoted_ensemble",
    "sha256_path",
]

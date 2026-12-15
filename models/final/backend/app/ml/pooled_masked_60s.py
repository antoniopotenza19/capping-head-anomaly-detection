"""Shared masked CORE4 weights, with independent machine-local calibration.

Consumes qualified windows from ProductionPreprocessor; never ingests raw
status, fits a global scaler, or interprets an alert as a certified fault.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from app.analytics.production_preprocessing import ProductionPreprocessor
from app.analytics.week_calibration import DayCalibration
from app.ml.hierarchical_autoencoder import reconstruction_errors, threshold_cv, validate_matrix
from app.ml.hierarchical_model_v3 import hierarchical_weights
from app.ml.masked_training import (
    MaskedDenseLayerNormAE,
    MaskedTrainingConfig,
    fit_masked_autoencoder,
)

FEATURES = ("Signal1", "Signal2", "Signal3", "Signal4")
POOLED_MACHINES = ("M0", "M1", "M3", "M4", "M5")
SEEDS = (42, 2026, 7)
KEY = ["machine", "head", "endpoint"]


def fingerprint(value: dict) -> str:
    # Canonicalize integer dictionary keys and tuples before hashing/persistence.
    normalized = json.loads(json.dumps(value, allow_nan=False))
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def file_hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def model_plan() -> dict[str, tuple[str, ...]]:
    """M2/M6 cannot enter pooled fitting, including a held-out validation set."""
    result = {"POOLED": POOLED_MACHINES}
    result.update(
        {f"LOMO_{m}": tuple(x for x in POOLED_MACHINES if x != m) for m in POOLED_MACHINES}
    )
    result.update({f"SPECIFIC_{m}": (m,) for m in (*POOLED_MACHINES, "M2")})
    return result


def check_windows(frame: pd.DataFrame, phase: str | None = None) -> None:
    required = {
        *KEY,
        "day",
        "phase",
        "window_seconds",
        "anchor",
        "scoreable",
        "fit_allowed",
        "peer_allowed",
        "flag0_rows",
        "flag1_rows",
        *("z_" + f for f in FEATURES),
    }
    if not required <= set(frame) or frame.empty:
        raise ValueError("Missing qualified-window contract or empty population")
    if frame[KEY + ["day", "phase"]].isna().any().any() or frame[KEY].duplicated().any():
        raise ValueError("Missing identity or duplicate machine/head/endpoint")
    if not frame.window_seconds.eq(60).all():
        raise ValueError("Only verified 60-second windows are compatible")
    if not frame.phase.isin(["fit", "validation", "calibration", "evaluation"]).all():
        raise ValueError("Unknown phase")
    for name in ["anchor", "scoreable", "fit_allowed", "peer_allowed"]:
        if frame[name].dtype != bool:
            raise ValueError("Window eligibility must be boolean and complete")
    if not frame.scoreable.all():
        raise ValueError("Keep unscoreable rows in the upstream audit, not in model input")
    counts = frame[["flag0_rows", "flag1_rows"]].to_numpy(float)
    endpoints = frame.endpoint.to_numpy(float)
    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
        or not np.isfinite(endpoints).all()
        or (endpoints % 10 != 0).any()
    ):
        raise ValueError("Invalid reading counts or endpoint grid")
    if phase is not None:
        if not frame.phase.eq(phase).all():
            raise ValueError(f"Expected only {phase} windows")
        if not (
            frame.anchor & frame.fit_allowed & frame.flag0_rows.gt(0) & frame.flag1_rows.eq(0)
        ).all():
            raise ValueError("Training/validation/calibration require clean FLAG0 anchors")
        if (endpoints % 60 != 0).any():
            raise ValueError("Anchor endpoints must be non-overlapping")
    matrix(frame)


def matrix(frame: pd.DataFrame) -> np.ndarray:
    values = validate_matrix(frame[["z_" + f for f in FEATURES]].to_numpy(), name="CORE4")
    if values.shape[1] != 4:
        raise ValueError("CORE4 order/width mismatch")
    return values


@dataclass
class MaskedEnsemble:
    models: dict[int, MaskedDenseLayerNormAE]
    trained_machines: tuple[str, ...]
    history: dict[int, dict]

    def __post_init__(self):
        if set(self.models) != set(SEEDS):
            raise ValueError("All three frozen seeds are required")
        if not self.trained_machines or len(set(self.trained_machines)) != len(
            self.trained_machines
        ):
            raise ValueError("Invalid training scope")
        for model in self.models.values():
            if not isinstance(model, MaskedDenseLayerNormAE) or model.encoder[0].in_features != 4:
                raise ValueError("A classical checkpoint is not a masked CORE4 model")
            model.eval()

    @property
    def sha256(self) -> str:
        return fingerprint(
            {
                "features": list(FEATURES),
                "machines": list(self.trained_machines),
                "states": {
                    str(seed): {
                        k: v.detach().cpu().tolist()
                        for k, v in self.models[seed].state_dict().items()
                    }
                    for seed in SEEDS
                },
            }
        )

    def score(self, frame: pd.DataFrame) -> pd.DataFrame:
        check_windows(frame)
        values = matrix(frame)
        result = frame[[*KEY, "day", "anchor"]].copy()
        errors = []
        for seed in SEEDS:
            self.models[seed].eval()
            result[f"score_{seed}"], squared = reconstruction_errors(self.models[seed], values)
            errors.append(squared)
        result["score"] = result[[f"score_{s}" for s in SEEDS]].mean(axis=1)
        squared = np.mean(errors, axis=0)
        for index, feature in enumerate(FEATURES):
            result["squared_" + feature] = squared[:, index]
        # This is input-deviation attribution, NOT neural causal attribution.
        result["dominant_z_feature"] = np.asarray(FEATURES)[np.abs(values).argmax(axis=1)]
        return result

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=False)
        paths = {}
        for seed in SEEDS:
            path = folder / f"MASKED_{seed}.pt"
            torch.save(self.models[seed].state_dict(), path)
            paths[path.name] = file_hash(path)
        manifest = {
            "version": "pooled_masked_core4_60s_v1",
            "features": list(FEATURES),
            "seeds": list(SEEDS),
            "trained_machines": list(self.trained_machines),
            "checkpoints": paths,
            "history": self.history,
        }
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))

    @classmethod
    def load(cls, folder: Path) -> MaskedEnsemble:
        manifest = json.loads((folder / "manifest.json").read_text())
        if (
            manifest["version"] != "pooled_masked_core4_60s_v1"
            or manifest["features"] != list(FEATURES)
            or manifest["seeds"] != list(SEEDS)
        ):
            raise ValueError("Incompatible model manifest")
        models = {}
        for seed in SEEDS:
            name = f"MASKED_{seed}.pt"
            path = folder / name
            if file_hash(path) != manifest["checkpoints"][name]:
                raise ValueError("Checkpoint hash changed")
            models[seed] = load_masked_checkpoint(path)
        return cls(models, tuple(manifest["trained_machines"]), manifest["history"])


def load_masked_checkpoint(path: Path) -> MaskedDenseLayerNormAE:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "mask_values" not in state or "mask_projection.weight" not in state:
        raise ValueError("Checkpoint is classical, not masked; explicit new fit required")
    model = MaskedDenseLayerNormAE(4, 8, 2)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def fit_shared_model(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    scope: str = "POOLED",
    recipe: MaskedTrainingConfig = MaskedTrainingConfig(),
) -> MaskedEnsemble:
    plan = model_plan()
    if scope not in plan:
        raise ValueError("Unknown frozen model scope")
    expected = set(plan[scope])
    for frame, phase in [(training, "fit"), (validation, "validation")]:
        check_windows(frame, phase)
        if set(frame.machine) != expected:
            raise ValueError("Training/validation machine scope differs from frozen plan")
    if recipe.augmentation_std != 0:
        raise ValueError("The requested model has no noise augmentation")
    if (
        recipe.hidden_dim,
        recipe.latent_dim,
        recipe.masked_features,
        recipe.clean_fraction,
        recipe.visible_loss_weight,
    ) != (8, 2, 1, 0.25, 0.1):
        raise ValueError("The requested masked architecture/recipe must remain fixed")
    if (np.abs(matrix(training)).max(axis=1) > 3.5).any():
        raise ValueError("Training must use the fit-only central core")
    for machine in expected:
        train = training.loc[training.machine.eq(machine)]
        valid = validation.loc[validation.machine.eq(machine)]
        if len(train) < 1000 or train["head"].nunique() < 4:
            raise ValueError("Insufficient training support; no threshold relaxation")
        if set(train["head"]) != set(valid["head"]):
            raise ValueError("Validation lacks training heads")
        if train.endpoint.max() >= valid.endpoint.min():
            raise ValueError("Validation overlaps training")
    models, metadata = {}, {}
    for seed in SEEDS:
        config = MaskedTrainingConfig(**{**asdict(recipe), "seed": seed})
        fitted = fit_masked_autoencoder(
            matrix(training),
            matrix(validation),
            hierarchical_weights(training),
            hierarchical_weights(validation),
            config,
        )
        models[seed] = fitted.model
        metadata[seed] = {
            "recipe": asdict(config),
            "best_epoch": fitted.best_epoch,
            "validation_loss": fitted.best_validation_loss,
            "epochs": fitted.history,
            "validation_last_endpoint": {
                m: int(validation.loc[validation.machine.eq(m), "endpoint"].max())
                for m in sorted(expected)
            },
        }
    return MaskedEnsemble(models, tuple(sorted(expected)), metadata)


@dataclass(frozen=True)
class LocalCalibration:
    machine: str
    heads: tuple[str, ...]
    reference_hash: str
    model_hash: str
    threshold: float
    seed_thresholds: dict[int, float]
    first_endpoint: int
    last_endpoint: int
    diagnostics: dict

    def __post_init__(self):
        if (
            not self.machine
            or not self.heads
            or len(set(self.heads)) != len(self.heads)
            or self.first_endpoint > self.last_endpoint
            or set(self.seed_thresholds) != set(SEEDS)
            or not np.isfinite([self.threshold, *self.seed_thresholds.values()]).all()
            or min(self.threshold, *self.seed_thresholds.values()) <= 0
        ):
            raise ValueError("Invalid local calibration; no threshold fallback")

    @property
    def sha256(self) -> str:
        return fingerprint(asdict(self))


def calibrate_machine(
    ensemble: MaskedEnsemble, frame: pd.DataFrame, processor: ProductionPreprocessor
) -> LocalCalibration:
    check_windows(frame, "calibration")
    machine = processor.config.machine
    if processor.config.features != FEATURES or processor.config.window_seconds != 60:
        raise ValueError("Incompatible machine-local preprocessing")
    if set(frame.machine) != {machine} or set(frame["head"]) != set(processor.config.heads):
        raise ValueError("Calibration needs one machine and all expected heads")
    if len(frame) < 200 or frame.day.nunique() < 3:
        raise ValueError("Calibration needs 200 anchors and three productive days")
    state = processor.export_state()
    if frame.endpoint.min() <= state["fit_last_endpoint"]:
        raise ValueError("Calibration overlaps fitted preprocessing")
    for history in ensemble.history.values():
        last = history.get("validation_last_endpoint", {}).get(machine)
        if last is not None and frame.endpoint.min() <= last:
            raise ValueError("Calibration overlaps neural validation")
    scores = ensemble.score(frame)
    diagnostic = DayCalibration(scores).diagnostics()
    thresholds = {
        seed: DayCalibration(
            scores[["day", "head", f"score_{seed}"]].rename(columns={f"score_{seed}": "score"})
        ).threshold()
        for seed in SEEDS
    }
    if diagnostic["threshold"] <= 0 or min(thresholds.values()) <= 0:
        raise ValueError("Degenerate threshold; no fallback")
    diagnostic["seed_threshold_cv"] = threshold_cv(list(thresholds.values()))
    return LocalCalibration(
        machine,
        processor.config.heads,
        fingerprint(state),
        ensemble.sha256,
        diagnostic["threshold"],
        thresholds,
        int(frame.endpoint.min()),
        int(frame.endpoint.max()),
        diagnostic,
    )


def infer_machine(
    ensemble: MaskedEnsemble,
    processor: ProductionPreprocessor,
    calibration: LocalCalibration,
    windows: pd.DataFrame,
) -> pd.DataFrame:
    if (
        processor.config.machine != calibration.machine
        or fingerprint(processor.export_state()) != calibration.reference_hash
        or ensemble.sha256 != calibration.model_hash
    ):
        raise ValueError("Model or machine-local reference changed after calibration")
    if (
        not windows.phase.eq("evaluation").all()
        or windows.endpoint.min() <= calibration.last_endpoint
    ):
        raise ValueError("Prospective inference must follow calibration")
    transformed = processor.transform(windows)
    # Preserve N/D in output; do not turn missing references into normal scores.
    eligible = transformed.scoreable & (transformed.flag0_rows.gt(0) | transformed.peer_allowed)
    result = transformed.copy()
    scored = ensemble.score(transformed.loc[eligible]) if eligible.any() else None
    result["score"] = np.nan
    for name in [*(f"score_{s}" for s in SEEDS), *("squared_" + f for f in FEATURES)]:
        result[name] = np.nan
    result["alert"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    result["dominant_z_feature"] = None
    if scored is not None:
        for name in ["score", *(f"score_{s}" for s in SEEDS), *("squared_" + f for f in FEATURES)]:
            result.loc[eligible, name] = scored[name].to_numpy()
        result.loc[eligible, "dominant_z_feature"] = scored.dominant_z_feature.to_numpy()
        result.loc[eligible, "alert"] = scored.score.gt(calibration.threshold).to_numpy()
    result["threshold"] = calibration.threshold
    result["calibration_hash"] = calibration.sha256
    return result


def persist_calibration(calibration: LocalCalibration, scores: pd.DataFrame, folder: Path) -> None:
    """Write a new calibration bundle; never overwrite a previous threshold."""
    if (
        set(scores.machine) != {calibration.machine}
        or not set(scores["head"]) == set(calibration.heads)
        or scores[KEY].duplicated().any()
        or not scores.anchor.all()
        or (scores.endpoint % 60 != 0).any()
        or scores.endpoint.min() != calibration.first_endpoint
        or scores.endpoint.max() != calibration.last_endpoint
    ):
        raise ValueError("Persisted calibration population differs from local scope")
    for col, expected in [
        ("score", calibration.threshold),
        *((f"score_{s}", calibration.seed_thresholds[s]) for s in SEEDS),
    ]:
        values = scores[["day", "head", col]].rename(columns={col: "score"})
        if DayCalibration(values).threshold() != expected:
            raise ValueError("Persisted calibration scores do not reproduce threshold")
    folder.mkdir(parents=True, exist_ok=False)
    scores.to_parquet(folder / "scores.parquet", index=False)
    (folder / "threshold.json").write_text(
        json.dumps(asdict(calibration), indent=2, allow_nan=False)
    )
    manifest = {
        "calibration_sha256": calibration.sha256,
        "files": {name: file_hash(folder / name) for name in ["scores.parquet", "threshold.json"]},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))


def common_scoreable(left: pd.DataFrame, right: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Explicit matched population and unmatched audit, never implicit row alignment."""
    if any(f[KEY].duplicated().any() or f[KEY].isna().any().any() for f in [left, right]):
        raise ValueError("Invalid comparison keys")
    joined = left.merge(
        right,
        on=KEY,
        how="outer",
        suffixes=("_left", "_right"),
        indicator=True,
        validate="one_to_one",
    )
    valid = (
        joined["_merge"].eq("both")
        & np.isfinite(joined.score_left)
        & np.isfinite(joined.score_right)
    )
    return joined.loc[valid].copy(), joined.loc[~valid].copy()


def alert_jaccard(left, right) -> float | None:
    a, b = np.asarray(left, bool), np.asarray(right, bool)
    if a.shape != b.shape:
        raise ValueError("Jaccard requires a common population")
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else None


def minimum_seed_jaccard(scores: pd.DataFrame, calibration: LocalCalibration) -> float | None:
    parts = [
        alert_jaccard(
            scores[f"score_{a}"] > calibration.seed_thresholds[a],
            scores[f"score_{b}"] > calibration.seed_thresholds[b],
        )
        for a, b in combinations(SEEDS, 2)
    ]
    return min(parts) if all(p is not None for p in parts) else None


def protocol_verdict(gates: dict[str, bool | None]) -> str:
    if set(gates) != {"G1", "G2", "G3", "G4", "G5"}:
        raise ValueError("All five preregistered gates are required")
    if any(value is not None and type(value) is not bool for value in gates.values()):
        raise ValueError("Gate values must be boolean or N/D")
    if all(value is True for value in gates.values()):
        return "ADOPT_POOLED_LOCAL_CALIBRATION"
    if all(gates[name] is True for name in ["G1", "G2", "G5"]) and (
        gates["G3"] is False or gates["G4"] is False
    ):
        return "PARTIAL_POOLED"
    return "KEEP_MACHINE_SPECIFIC"

"""Caricamento verificato e score medio dei tre checkpoint masked salvati."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from app.workspace.inference_store import digest as file_hash

from .backbone import reconstruction_errors, validate_matrix
from .masking import MaskedDenseLayerNormAE

FEATURES = ("Signal1", "Signal2", "Signal3", "Signal4")
SEEDS = (42, 2026, 7)
KEY = ["machine", "head", "endpoint"]


def fingerprint(value: dict) -> str:
    # Canonicalize integer dictionary keys and tuples before hashing/persistence.
    """Calcola un hash canonico indipendente dall'ordine delle chiavi JSON."""
    normalized = json.loads(json.dumps(value, allow_nan=False))
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def check_windows(frame: pd.DataFrame, phase: str | None = None) -> None:
    """Verifica identità, fase, cadenza e ammissibilità delle finestre CORE4."""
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
    """Estrae le quattro coordinate normalizzate nell'ordine congelato."""
    values = validate_matrix(frame[["z_" + f for f in FEATURES]].to_numpy(), name="CORE4")
    if values.shape[1] != 4:
        raise ValueError("CORE4 order/width mismatch")
    return values


@dataclass
class MaskedEnsemble:
    """Ensemble G congelato: tre seed (42, 2026, 7) il cui score è la media dei tre MSE."""

    models: dict[int, MaskedDenseLayerNormAE]
    trained_machines: tuple[str, ...]
    history: dict[int, dict]

    def __post_init__(self):
        """Richiede tutti e tre i seed masked CORE4 e disabilita il training."""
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
        """Identifica insieme feature, macchine di fit e tutti i pesi dei seed."""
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
        """Media gli errori dei tre seed e conserva i contributi delle feature."""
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
        """Scrive un nuovo bundle di checkpoint con hash, senza sovrascrivere."""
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
        """Verifica manifest e hash prima di ricostruire i tre modelli."""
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
    """Verifica i parametri masked e carica i pesi salvati in modalità eval."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "mask_values" not in state or "mask_projection.weight" not in state:
        raise ValueError("Checkpoint is classical, not masked; explicit new fit required")
    model = MaskedDenseLayerNormAE(4, 8, 2)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

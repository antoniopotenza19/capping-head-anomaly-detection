"""Stato fit-only per macchina e trasformazione delle finestre successive."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from app.anomaly_detection.preprocessing.windows import peer_values
from app.anomaly_detection.statistics.references import (
    fit_central_reference,
    minimum_peer_count,
)


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configurazione del preprocessing: macchina, testine, feature e finestre da 60 s."""

    machine: str
    heads: tuple[str, ...]
    features: tuple[str, ...] = ("Signal1", "Signal2", "Signal3", "Signal4")
    window_seconds: int = 60
    minimum_provider_windows: int = 200
    minimum_reference_windows: int = 200
    central_cutoff: float = 3.5
    epsilon: float = 1e-9

    def __post_init__(self):
        """Valida identità, supporto e limiti della configurazione."""
        if len(self.heads) < 4 or len(set(self.heads)) != len(self.heads):
            raise ValueError("Peer pipeline requires at least four unique expected heads")
        if not self.features or len(set(self.features)) != len(self.features):
            raise ValueError("Features must be nonempty and unique")
        if (
            not self.machine
            or self.window_seconds <= 0
            or not np.isfinite([self.epsilon, self.central_cutoff]).all()
            or self.epsilon <= 0
            or self.central_cutoff <= 0
        ):
            raise ValueError("Invalid preprocessing policy")
        if min(self.minimum_provider_windows, self.minimum_reference_windows) < 2:
            raise ValueError("Insufficient reference/provider policy")


class ProductionPreprocessor:
    """Fits one machine; pooled neural training concatenates transformed machines."""

    def __init__(self, config: PreprocessingConfig):
        """Inizializza la macchina senza stimare ancora alcun riferimento."""
        self.config = config
        self.state: dict | None = None

    def _check(self, frame: pd.DataFrame):
        """Rifiuta finestre con schema, identità, fase o conteggi incoerenti."""
        required = {
            "machine",
            "head",
            "phase",
            "endpoint",
            "window_seconds",
            "warmup",
            "boundary",
            "ambiguous",
            "anchor",
            "minimum_readings",
            "peer_allowed",
            "fit_allowed",
            "flag0_rows",
            "flag1_rows",
        }
        required |= set(self.config.features) | {f + "_count" for f in self.config.features}
        if not required <= set(frame):
            raise ValueError(f"Missing causal-window fields: {sorted(required - set(frame))}")
        if frame.empty or set(frame.machine) != {self.config.machine}:
            raise ValueError("Machine scope mismatch or empty input")
        if not set(frame["head"]) <= set(self.config.heads):
            raise ValueError("Unexpected head identity")
        if not frame.window_seconds.eq(self.config.window_seconds).all():
            raise ValueError("Window representation mismatch")
        if not frame.phase.isin(["fit", "validation", "calibration", "evaluation"]).all():
            raise ValueError("Unknown phase")
        if frame.loc[~frame.ambiguous, ["head", "endpoint"]].duplicated().any():
            raise ValueError("Duplicate nonambiguous key")
        if frame.groupby("endpoint").phase.nunique().gt(1).any():
            raise ValueError("Simultaneous heads disagree on phase")
        if (frame[["flag0_rows", "flag1_rows"]] < 0).any().any():
            raise ValueError("Invalid reading counts")
        counts = frame[
            ["minimum_readings", "flag0_rows", "flag1_rows"]
            + [f + "_count" for f in self.config.features]
        ].to_numpy(float)
        if (
            not np.isfinite(counts).all()
            or (counts < 0).any()
            or (counts != np.floor(counts)).any()
        ):
            raise ValueError("Counts must be finite nonnegative integers")
        if frame.minimum_readings.lt(1).any():
            raise ValueError("Minimum support must be positive")
        if not np.isfinite(frame.endpoint.to_numpy(float)).all():
            raise ValueError("Endpoints must be finite")
        flags = ["warmup", "boundary", "ambiguous", "anchor", "peer_allowed", "fit_allowed"]
        if any(frame[f].dtype != bool for f in flags):
            raise ValueError("Window flags must be boolean, without missing values")

    def _peers(self, frame, providers):
        """Calcola residui dai provider congelati, rispettando la fase originale."""
        result = frame.copy()
        allowed = ~result.warmup & ~result.boundary & ~result.ambiguous
        for feature in self.config.features:
            supported = result[feature + "_count"].ge(result.minimum_readings)
            supported &= np.isfinite(result[feature])
            result["supported"] = supported
            peer_frame = result.copy(deep=False)
            clean_flag0 = result.fit_allowed & result.flag0_rows.gt(0) & result.flag1_rows.eq(0)
            peer_frame["peer_allowed"] = result.peer_allowed & (
                result.phase.eq("evaluation") | clean_flag0
            )
            peer, common, n = peer_values(
                peer_frame,
                feature,
                set(providers[feature]),
                minimum_peer_count(len(self.config.heads)),
            )
            residual = result[feature].to_numpy(float) - peer
            residual[~(allowed & supported).to_numpy()] = np.nan
            result["peer_" + feature] = peer
            result["common_" + feature] = common
            result["peers_" + feature] = n
            result["residual_" + feature] = residual
        return result

    def fit(self, fit_windows: pd.DataFrame) -> ProductionPreprocessor:
        """Stima provider e riferimenti esclusivamente sugli anchor FLAG0 puliti."""
        self._check(fit_windows)
        if self.state is not None:
            raise RuntimeError("Already fitted; create a new version for recalibration")
        if not fit_windows.phase.eq("fit").all():
            raise ValueError("Reference fitting accepts fit phase ONLY")
        requirements = {}
        for head in self.config.heads:
            values = fit_windows.loc[fit_windows["head"].eq(head), "minimum_readings"].unique()
            if len(values) > 1:
                raise ValueError("Per-head reading policy must be frozen before fitting")
            requirements[head] = int(values[0]) if len(values) else None
        base = fit_windows.fit_allowed & fit_windows.anchor
        base &= fit_windows.flag0_rows.gt(0) & fit_windows.flag1_rows.eq(0)
        base &= ~fit_windows.warmup & ~fit_windows.boundary & ~fit_windows.ambiguous
        providers = {}
        for feature in self.config.features:
            good = base & fit_windows[feature + "_count"].ge(fit_windows.minimum_readings)
            good &= np.isfinite(fit_windows[feature])
            selected = []
            for head, group in fit_windows.loc[good].groupby("head"):
                values = group[feature].to_numpy(float)
                spread = np.subtract(*np.quantile(values, [0.75, 0.25]))
                if (
                    len(values) >= self.config.minimum_provider_windows
                    and spread > self.config.epsilon
                ):
                    selected.append(head)
            providers[feature] = sorted(selected)
        residuals = self._peers(fit_windows, providers)
        references = {}
        for head in self.config.heads:
            references[head] = {}
            for feature in self.config.features:
                values = residuals.loc[base & residuals["head"].eq(head), "residual_" + feature]
                values = values.loc[np.isfinite(values)].to_numpy(float)
                ref = None
                if len(values) >= self.config.minimum_reference_windows:
                    ref = fit_central_reference(
                        values,
                        estimator="MAD",
                        cutoff=self.config.central_cutoff,
                        epsilon=self.config.epsilon,
                    )
                references[head][feature] = (
                    asdict(ref)
                    if ref is not None and ref.retained >= self.config.minimum_reference_windows
                    else None
                )
        self.state = {
            "version": "production_peer_fit_only_v1",
            "config": asdict(self.config),
            "providers": providers,
            "references": references,
            "minimum_readings": requirements,
            "fit_first_endpoint": int(fit_windows.endpoint.min()),
            "fit_last_endpoint": int(fit_windows.endpoint.max()),
        }
        return self

    def transform(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Applica lo stato salvato senza aggiornare centri, scale o provider."""
        self._check(windows)
        if self.state is None:
            raise RuntimeError("Fit or restore frozen state before transform")
        for head, group in windows.groupby("head"):
            expected = self.state["minimum_readings"][head]
            if expected is not None and not group.minimum_readings.eq(expected).all():
                raise ValueError("Future data cannot change fitted reading policy")
        fitting = windows.loc[windows.phase.eq("fit")]
        if not fitting.empty and (
            fitting.endpoint.min() < self.state["fit_first_endpoint"]
            or fitting.endpoint.max() > self.state["fit_last_endpoint"]
        ):
            raise ValueError("Fit transform is outside the fitted period")
        later = windows.loc[~windows.phase.eq("fit")]
        if not later.empty and later.endpoint.min() <= self.state["fit_last_endpoint"]:
            raise ValueError("Non-fit phase overlaps fitted reference period")
        result = self._peers(windows, self.state["providers"])
        for feature in self.config.features:
            result["z_" + feature] = np.nan
            for head in self.config.heads:
                ref = self.state["references"][head][feature]
                if ref is not None:
                    selected = result["head"].eq(head)
                    result.loc[selected, "z_" + feature] = (
                        result.loc[selected, "residual_" + feature] - ref["center"]
                    ) / ref["scale"]
        values = result[["z_" + f for f in self.config.features]].to_numpy(float)
        result["scoreable"] = np.isfinite(values).all(axis=1)
        result["stat_score"] = np.where(result.scoreable, np.max(np.abs(values), axis=1), np.nan)
        result["central_core"] = result.scoreable & result.stat_score.le(self.config.central_cutoff)
        supported = np.logical_and.reduce(
            [
                result[f + "_count"].ge(result.minimum_readings) & np.isfinite(result[f])
                for f in self.config.features
            ]
        )
        enough = np.logical_and.reduce(
            [
                result["peers_" + f].ge(minimum_peer_count(len(self.config.heads)))
                for f in self.config.features
            ]
        )
        result["reason"] = np.select(
            [
                result.ambiguous,
                result.boundary,
                result.warmup,
                ~supported,
                ~enough,
                result.scoreable,
            ],
            [
                "AMBIGUOUS_ENDPOINT",
                "BOUNDARY_AT_ENDPOINT",
                "WARMUP",
                "INSUFFICIENT_FEATURE_SUPPORT",
                "INSUFFICIENT_PEERS",
                "SCOREABLE",
            ],
            default="DEGENERATE_REFERENCE",
        )
        return result

    def export_state(self) -> dict:
        """Esporta una copia indipendente dello stato, senza alias modificabili."""
        import copy

        if self.state is None:
            raise RuntimeError("Not fitted")
        return copy.deepcopy(self.state)

    @classmethod
    def restore(cls, state: dict) -> ProductionPreprocessor:
        """Ripristina e valida identità, supporto e scale del riferimento salvato."""
        import copy

        config = dict(state["config"])
        config["heads"], config["features"] = tuple(config["heads"]), tuple(config["features"])
        if state["version"] != "production_peer_fit_only_v1":
            raise ValueError("Unknown reference version")
        processor = cls(PreprocessingConfig(**config))
        processor.state = copy.deepcopy(state)
        if set(state["references"]) != set(processor.config.heads):
            raise ValueError("Restored head identities mismatch")
        if set(state["minimum_readings"]) != set(processor.config.heads):
            raise ValueError("Restored reading policy mismatch")
        for feature in processor.config.features:
            if not set(state["providers"][feature]) <= set(processor.config.heads):
                raise ValueError("Restored provider identities mismatch")
        for refs in processor.state["references"].values():
            if set(refs) != set(processor.config.features):
                raise ValueError("Restored feature identities mismatch")
            for ref in refs.values():
                if ref is not None and (
                    not np.isfinite([ref["center"], ref["scale"]]).all()
                    or ref["scale"] <= processor.config.epsilon
                ):
                    raise ValueError("Invalid restored reference scale")
        return processor


def model_population_masks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Core restriction applies only to fit, never to future anomaly evaluation."""
    clean = frame.scoreable & frame.fit_allowed & frame.anchor
    clean &= frame.flag0_rows.gt(0) & frame.flag1_rows.eq(0)
    return {
        "fit": clean & frame.phase.eq("fit") & frame.central_core,
        "validation": clean & frame.phase.eq("validation"),
        "calibration": clean & frame.phase.eq("calibration"),
        "evaluation": frame.scoreable
        & frame.phase.eq("evaluation")
        & (frame.flag0_rows.gt(0) | frame.peer_allowed),
    }


def evaluation_reading_weights(frame: pd.DataFrame) -> pd.DataFrame:
    """No score attribution to non-OK FLAG1; all scoreable FLAG0 remains covered."""
    evaluation = model_population_masks(frame)["evaluation"]
    return pd.DataFrame(
        {
            "flag0_covered": frame.flag0_rows.where(evaluation, 0),
            "flag1_ok_covered": frame.flag1_rows.where(evaluation & frame.peer_allowed, 0),
        },
        index=frame.index,
    )

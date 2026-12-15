# ruff: noqa: E501
"""Frozen CORE3 detectors and causal event state, without data access or fitting on reload."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest

from app.ml.multisignal_pca import FEATURES
from app.ml.multisignal_pca import calibrate as original_calibrate

STAT = "STAT_CORE3_REFERENCE"
PCA = "PCA_Q_REFERENCE"
D2 = "MAHALANOBIS_FULL_V2"
IF = "IF_CORE3_V2"
METHODS = ("STAT_A", "STAT_B", STAT, PCA, D2, IF, "IF_SEED1729", "IF_SEED2026")
PRINCIPAL = (STAT, PCA, D2, IF)
FEATURE_SET = {m: "A" if m == "STAT_A" else "B" if m == "STAT_B" else "C" for m in METHODS}
SEEDS = {IF: 42, "IF_SEED1729": 1729, "IF_SEED2026": 2026}
IF_PARAMS = {
    "n_estimators": 300,
    "max_features": 1.0,
    "bootstrap": False,
    "warm_start": False,
    "contamination": "auto",
    "n_jobs": 2,
}
RELATIVE_EIGEN_GUARD = 1e-12
RTOL, ATOL = 1e-10, 1e-10


def checked_x(x, columns=FEATURES):
    if tuple(columns) != FEATURES:
        raise ValueError("Frozen CORE3 input order mismatch")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite n by 3 canonical float64 array")
    return x


@dataclass
class FullDistance:
    mean: np.ndarray
    covariance: np.ndarray
    eigenvalues: np.ndarray
    components: np.ndarray
    supported: bool
    condition: float
    reason: str

    @classmethod
    def fit(cls, x):
        x = checked_x(x)
        mu = x.mean(axis=0)
        u = x - mu
        _, singular, vt = np.linalg.svd(u, full_matrices=False)
        eig = singular**2 / (len(x) - 1)
        cov = u.T @ u / (len(x) - 1)
        condition = float(eig[0] / eig[-1]) if eig[-1] > 0 else float("inf")
        supported = bool(eig[0] > 0 and eig[-1] > RELATIVE_EIGEN_GUARD * eig[0])
        return cls(
            mu,
            cov,
            eig,
            vt,
            supported,
            condition,
            "supported" if supported else "rank_or_condition_guard",
        )

    def scores(self, x):
        x = checked_x(x)
        if not self.supported:
            return {
                k: np.full(len(x), np.nan) for k in (D2, "T2_parallel", "Q_sum", "Q_standardized")
            }
        u = x - self.mean
        t = u @ self.components.T
        terms = t**2 / self.eigenvalues
        qsum = np.sum((u - t[:, :2] @ self.components[:2]) ** 2, axis=1)
        result = {
            "T2_parallel": terms[:, :2].sum(axis=1),
            "Q_sum": qsum,
            "Q_standardized": qsum / self.eigenvalues[2],
        }
        result[D2] = result["T2_parallel"] + result["Q_standardized"]
        for j in range(3):
            result[f"D2_axis_{j+1}"] = terms[:, j]
        return result


def fit_forests(x, sensitivity=True):
    x = checked_x(x)
    return {
        method: IsolationForest(**IF_PARAMS, random_state=seed, max_samples=min(256, len(x))).fit(x)
        for method, seed in SEEDS.items()
        if sensitivity or seed == 42
    }


def score_bundle(x, pca, distance, forests):
    x = checked_x(x)
    scores = {
        "STAT_A": np.abs(x[:, 0]),
        "STAT_B": np.abs(x[:, :2]).max(axis=1),
        STAT: np.abs(x).max(axis=1),
        PCA: np.mean((x - pca.reconstruct(x)) ** 2, axis=1),
    }
    scores.update(distance.scores(x))
    scores.update({method: -model.score_samples(x) for method, model in forests.items()})
    return scores


def calibrate(frame, method):
    finite = frame.filter(pl.col(method).is_finite())
    if not finite.height:
        return {
            "head_id": frame["head_id"][0] if frame.height else None,
            "method": method,
            "threshold": None,
            "status": "no_finite_calibration",
            "points": frame.height,
            "finite_points": 0,
            "days": 0,
            "meaningful_distinct_scores": 0,
        }
    f = finite.with_columns(pl.col(method).alias("V_score"), pl.lit("calibration").alias("phase"))
    result = original_calibrate(f, "V")
    result["method"] = method
    result["input_points"] = frame.height
    return result


def decision_arrays(scores, threshold, valid=None):
    score = np.asarray(scores)
    available = np.isfinite(score) & (threshold is not None)
    if valid is not None:
        available &= valid
    candidate = (
        available & (score > threshold) if threshold is not None else np.zeros(len(score), bool)
    )
    marginal = (
        (
            available
            & (
                np.abs(score - threshold)
                <= 64
                * np.finfo(float).eps
                * np.maximum(np.maximum(np.abs(score), abs(threshold)), 1)
            )
        )
        if threshold is not None
        else np.zeros(len(score), bool)
    )
    return available, candidate, marginal


@dataclass
class EventState:
    """One ordered stream. Only trigger notifications are emitted; end remains mutable until closure."""

    pending: dict | None = None
    completed: list = field(default_factory=list)
    emissions: list = field(default_factory=list)
    last_start: int | None = None

    def close(self, reason, at):
        if self.pending and self.pending["windows"] >= 2:
            e = copy.deepcopy(self.pending)
            e.update(
                status="closed",
                closure_reason=reason,
                closed_at_s=at,
                censored=reason != "non_candidate",
                end_known=True,
            )
            self.completed.append(e)
        self.pending = None

    def update(self, row):
        start, end = int(row["start_s"]), int(row["start_s"]) + 60
        if self.last_start is not None and start <= self.last_start:
            raise ValueError("Replay requires unique increasing timestamps")
        self.last_start = start
        boundary = tuple(
            row[k]
            for k in (
                "machine",
                "head_id",
                "method",
                "schema_family",
                "context",
                "segment_id",
                "phase",
            )
        )
        if self.pending and (
            self.pending["boundary"] != boundary or self.pending["end_s"] != start
        ):
            self.close("boundary_or_gap", end)
        if not row["decision_available"] or not row["candidate"]:
            self.close("unavailable" if not row["decision_available"] else "non_candidate", end)
            return
        if self.pending is None:
            identity = "|".join(map(str, (*boundary, start)))
            self.pending = {
                k: row[k]
                for k in (
                    "machine",
                    "head_id",
                    "method",
                    "schema_family",
                    "context",
                    "segment_id",
                    "phase",
                )
            }
            self.pending.update(
                boundary=boundary,
                event_id=hashlib.sha256(identity.encode()).hexdigest()[:24],
                start_s=start,
                end_s=end,
                trigger_s=None,
                windows=0,
                max_score=float(row["score"]),
                threshold=row["threshold"],
            )
        e = self.pending
        e["windows"] += 1
        e["end_s"] = end
        e["max_score"] = max(e["max_score"], float(row["score"]))
        if e["windows"] == 2:
            e["trigger_s"] = end
            self.emissions.append(
                {k: e[k] for k in ("event_id", "start_s", "trigger_s", "head_id", "method")}
            )

    def snapshot(self):
        result = copy.deepcopy(self.completed)
        if self.pending and self.pending["windows"] >= 2:
            result.append(
                dict(
                    copy.deepcopy(self.pending),
                    status="open",
                    closure_reason="observation_end",
                    closed_at_s=None,
                    censored=True,
                    end_known=False,
                )
            )
        for e in result:
            e.pop("boundary", None)
            e["duration_seconds"] = e["windows"] * 60
        return result

    def dump(self):
        return copy.deepcopy(self.__dict__)

    @classmethod
    def load(cls, value):
        value = copy.deepcopy(value)
        if value["pending"]:
            value["pending"]["boundary"] = tuple(value["pending"]["boundary"])
        for e in value["completed"]:
            e["boundary"] = tuple(e["boundary"])
        return cls(**value)


def replay(frame, method, threshold, chunk=0, restart=False, valid=None):
    available, candidate, marginal = decision_arrays(frame[method].to_numpy(), threshold, valid)
    state = EventState()
    cols = [
        "machine",
        "head_id",
        "schema_family",
        "context",
        "segment_id",
        "phase",
        "start_s",
        method,
    ]
    for i, row in enumerate(frame.select(cols).iter_rows(named=True)):
        if (
            chunk
            and i
            and i % chunk == 0
            and restart
            and len(frame) // 2 <= i < len(frame) // 2 + chunk
        ):
            state = EventState.load(state.dump())
        row.update(
            method=method,
            score=row.pop(method),
            threshold=threshold,
            decision_available=bool(available[i]),
            candidate=bool(candidate[i]),
        )
        state.update(row)
    return state, available, candidate, marginal

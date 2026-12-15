"""Single-window per-head PCA versus STAT on an immutable ordered feature contract."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.decomposition import PCA

from app.analytics.multisignal_candidate import CONTEXT, FAMILY, MACHINE, assert_unique
from scripts.native_statistical_sig1 import calibrate_native, eventize_native

FEATURES = ("sig1_median", "switch_median", "switch_mad")
CALIBRATION = {
    "calibration": {
        "phase": "calibration",
        "minimum_points_per_head": 1000,
        "minimum_disjoint_l1_windows_per_head": 100,
        "minimum_days": 7,
        "minimum_distinct_scores": 20,
        "quantile": 0.995,
        "method": "linear",
        "comparator": ">",
    }
}


def input_matrix(frame, columns=FEATURES):
    if tuple(columns) != FEATURES:
        raise ValueError("Frozen CORE3 column order mismatch")
    if frame["head_id"].n_unique() != 1:
        raise ValueError("One head per model call")
    assert_unique(frame)
    if frame.filter(
        (pl.col("machine") != MACHINE)
        | (pl.col("schema_family") != FAMILY)
        | (pl.col("context") != CONTEXT)
        | ~pl.col("core_complete")
        | (pl.col("window_end") > pl.datetime(2026, 6, 15))
        | ~pl.col("phase").is_in(["training", "calibration", "monitoring"])
    ).height:
        raise ValueError("Input outside qualified contract")
    x = frame.select([c + "__z" for c in columns]).to_numpy().astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite qualified input; no imputation")
    return x


@dataclass
class HeadPCA:
    head_id: str
    mean: np.ndarray
    components: np.ndarray
    eigenvalues: np.ndarray
    variance_ratio: np.ndarray
    rank: int
    diagnostics: dict

    @classmethod
    def fit(cls, training):
        if training["phase"].unique().to_list() != ["training"]:
            raise ValueError("Fit is training-only")
        x = input_matrix(training)
        model = PCA(n_components=2, svd_solver="full", whiten=False).fit(x)
        centered = x - model.mean_
        rank = int(np.linalg.matrix_rank(centered))
        var = np.var(centered, axis=0, ddof=1)
        energy = np.sum(centered**2, axis=1)
        count = max(1, int(np.ceil(0.01 * len(x))))
        diagnostics = {
            "training_windows": len(x),
            "feature_variance": var.tolist(),
            "training_covariance": np.cov(x, rowvar=False).tolist(),
            "feature_variance_fraction": (
                (var / var.sum()).tolist() if var.sum() else [0.0] * len(var)
            ),
            "top_1pct_rows_centered_energy_fraction": (
                float(np.sort(energy)[-count:].sum() / energy.sum()) if energy.sum() else 0.0
            ),
            "training_abs_z_max": np.max(np.abs(x), axis=0).tolist(),
            "rank": rank,
            "eigenvalues_all": np.linalg.eigvalsh(np.cov(x, rowvar=False))[::-1].tolist(),
        }
        return cls(
            training["head_id"][0],
            model.mean_,
            model.components_,
            model.explained_variance_,
            np.nan_to_num(model.explained_variance_ratio_),
            rank,
            diagnostics,
        )

    def reconstruct(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
            raise ValueError("Invalid ordered z matrix")
        return (x - self.mean) @ self.components.T @ self.components + self.mean

    def save(self, path):
        payload = {
            "head_id": self.head_id,
            "columns": FEATURES,
            "mean": self.mean.tolist(),
            "components": self.components.tolist(),
            "eigenvalues": self.eigenvalues.tolist(),
            "variance_ratio": self.variance_ratio.tolist(),
            "rank": self.rank,
            "diagnostics": self.diagnostics,
            "solver": "full",
            "whiten": False,
        }
        Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        p = json.loads(Path(path).read_text())
        if tuple(p["columns"]) != FEATURES or p["solver"] != "full" or p["whiten"]:
            raise ValueError("Serialized PCA contract mismatch")
        return cls(
            p["head_id"],
            *[
                np.array(p[k], dtype=np.float64)
                for k in ["mean", "components", "eigenvalues", "variance_ratio"]
            ],
            p["rank"],
            p["diagnostics"],
        )

    def scores(self, frame):
        x = input_matrix(frame)
        if frame["head_id"][0] != self.head_id:
            raise ValueError("Model belongs to another head")
        predicted = self.reconstruct(x)
        residual = x - predicted
        additions = []
        for j, name in enumerate(FEATURES):
            additions += [
                pl.Series(name + "__reconstruction_z", predicted[:, j]),
                pl.Series(name + "__residual", residual[:, j]),
                pl.Series(name + "__residual_squared", residual[:, j] ** 2),
            ]
        return frame.with_columns(
            additions
            + [
                pl.Series("STAT_score", np.abs(x).max(axis=1)),
                pl.Series("PCA_score", np.mean(residual**2, axis=1)),
                pl.col("window_start").dt.epoch("s").alias("start_s"),
                pl.col("window_start").dt.strftime("%Y-%m-%d").alias("day"),
                pl.col("sig1_median__segment_id").alias("segment_id"),
            ]
        )


def calibrate(frame, method):
    cal = frame.filter(pl.col("phase") == "calibration").with_columns(
        pl.col(method + "_score").alias("score")
    )
    result = calibrate_native(cal, CALIBRATION, 60)[0]
    values = cal["score"].to_numpy()
    tolerance = 64 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(values))))
    ordered = np.sort(values[np.isfinite(values)])
    meaningful = 0
    last = -np.inf
    for v in ordered:
        if v - last > tolerance:
            meaningful += 1
            last = v
    result.update(
        method=method, numerical_tolerance=tolerance, meaningful_distinct_scores=meaningful
    )
    if result["threshold"] is not None and (result["threshold"] <= tolerance or meaningful < 20):
        result.update(threshold=None, status="score_only_numerical_degeneracy")
    return result


def decisions(frame, method, threshold):
    value = threshold["threshold"]
    f = frame.with_columns(
        pl.col(method + "_score").alias("score"),
        pl.lit(value, dtype=pl.Float64).alias("threshold"),
        pl.lit(method).alias("detector_version"),
        pl.lit("|".join(FEATURES)).alias("dominant_channels"),
    )
    f = f.with_columns(
        (pl.col("score") - pl.col("threshold")).alias("margin"),
        (pl.col("score").is_finite()).alias("score_available"),
        pl.lit(value is not None).alias("threshold_available"),
        ((pl.col("phase") == "monitoring") & pl.lit(value is not None)).alias("decision_available"),
    )
    f = f.with_columns(
        (pl.col("decision_available") & (pl.col("score") > pl.col("threshold")))
        .fill_null(False)
        .alias("candidate"),
        (
            pl.col("margin").abs()
            <= 64
            * np.finfo(np.float64).eps
            * pl.max_horizontal(pl.col("score").abs(), pl.col("threshold").abs(), pl.lit(1.0))
        )
        .fill_null(False)
        .alias("numerical_frontier"),
    )
    return f


def events(frame, method):
    # Native eventization reused, with run-specific detector identity. Input contract fixes
    # machine/family; prefixing segment preserves those boundaries even in isolated tests.
    enriched = frame.with_columns(
        pl.concat_str(["machine", "schema_family", "segment_id"], separator="::").alias(
            "segment_id"
        )
    )
    result = eventize_native(enriched, 60)
    for i, event in enumerate(result):
        event["detector"] = method
        event["event_id"] = f"{method}:{event['head_id']}:{i:05d}"
        event["segment_id"] = event["segment_id"].split("::", 2)[2]
        event["machine"] = MACHINE
        event["schema_family"] = FAMILY
    return result

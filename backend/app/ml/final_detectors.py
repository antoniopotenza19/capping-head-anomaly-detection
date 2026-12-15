"""Own-head detector interface; calibration and event building remain external."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from app.ml.ad_v3_core import Model, scaler


@dataclass
class FinalDetector:
    kind: str
    features: tuple
    base: Model
    mean: np.ndarray | None = None
    components: np.ndarray | None = None
    pve: np.ndarray | None = None
    k: int | None = None
    k95: int | None = None

    @classmethod
    def fit(cls, x, features, kind, reference=None):
        if kind not in ["STAT_EXT", "D2_EXT", "PCA_Q_EXT"]:
            raise ValueError("Unknown final detector")
        base = Model.fit(x, features, "D2" if kind == "D2_EXT" else "STAT", reference)
        if base is None or not base.supported:
            return None
        m = cls(kind, tuple(features), base)
        if kind == "PCA_Q_EXT":
            z = base.standardize(x, features)
            m.mean = z.mean(axis=0)
            _, singular, components = np.linalg.svd(z - m.mean, full_matrices=False)
            m.pve = singular**2 / np.sum(singular**2)
            m.k = int(np.searchsorted(np.cumsum(m.pve), 0.90) + 1)
            m.k95 = int(np.searchsorted(np.cumsum(m.pve), 0.95) + 1)
            m.components = components
        return m

    def score(self, x, features):
        z = self.base.standardize(x, features)
        if self.kind != "PCA_Q_EXT":
            return self.base.score(x, features)
        if self.k >= len(features):
            return np.full(len(x), np.nan)
        reconstructed = (z - self.mean) @ self.components[: self.k].T @ self.components[
            : self.k
        ] + self.mean
        return np.sum((z - reconstructed) ** 2, axis=1)

    def explain_window(self, x):
        x = np.asarray(x, float).reshape(1, -1)
        z = self.base.standardize(x, self.features)[0]
        result = {
            "values": x[0].tolist(),
            "centers": self.base.center.tolist(),
            "scales": self.base.scale.tolist(),
            "signed_z": z.tolist(),
            "score": float(self.score(x, self.features)[0]),
        }
        if self.kind == "STAT_EXT":
            result["dominant_feature"] = self.features[int(np.argmax(np.abs(z)))]
        elif self.kind == "D2_EXT":
            u = z - self.base.mean
            result.update(
                mean=self.base.mean.tolist(),
                covariance=self.base.covariance.tolist(),
                contributions=(u * np.linalg.solve(self.base.covariance, u)).tolist(),
            )
        else:
            projected = (z - self.mean) @ self.components[: self.k].T
            recovered = projected @ self.components[: self.k] + self.mean
            result.update(
                projected=projected.tolist(),
                reconstruction=recovered.tolist(),
                native_reconstruction=(recovered * self.base.scale + self.base.center).tolist(),
                residual=(z - recovered).tolist(),
                k=self.k,
                pve=self.pve.tolist(),
                meaning="reconstruction, not prediction or mechanical cause",
            )
        return result

    def serialize(self, path):
        joblib.dump(self, Path(path))

    @staticmethod
    def load(path):
        return joblib.load(Path(path))


def fit_reference(x):
    return scaler(x)

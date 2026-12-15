"""AD V3: fixed-profile models and causal state, independent of data access."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import IsolationForest

BOUNDARY = ["machine", "head_id", "schema_family", "context", "phase", "segment_id"]


def scaler(x, minimum=200):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        return None
    center = np.median(x, axis=0)
    scale = 1.4826 * np.median(np.abs(x - center), axis=0)
    guard = 64 * np.finfo(float).eps * np.max(np.abs(x), axis=0)
    if len(x) < minimum or not np.all(scale > np.maximum(0, guard)):
        return None
    return {"center": center, "scale": scale, "points": len(x)}


@dataclass
class Model:
    features: tuple
    center: np.ndarray
    scale: np.ndarray
    mean: np.ndarray | None = None
    covariance: np.ndarray | None = None
    forest: object | None = None
    supported: bool = True
    condition: float | None = None

    @classmethod
    def fit(cls, x, features, kind, reference=None, trees=300, samples=256, seed=42):
        ref = reference if reference is not None else scaler(x)
        if ref is None:
            return None
        m = cls(tuple(features), np.array(ref["center"]), np.array(ref["scale"]))
        z = m.standardize(x, features)
        if kind == "D2":
            m.mean = z.mean(axis=0)
            m.covariance = np.atleast_2d(np.cov(z, rowvar=False, ddof=1))
            e = np.linalg.eigvalsh(m.covariance)
            m.supported = bool(e[-1] > 0 and e[0] > 1e-12 * e[-1])
            m.condition = float(e[-1] / e[0]) if e[0] > 0 else None
        elif kind == "IF":
            m.forest = IsolationForest(
                n_estimators=trees,
                max_samples=min(samples, len(z)),
                max_features=1.0,
                bootstrap=False,
                warm_start=False,
                contamination="auto",
                random_state=seed,
                n_jobs=2,
            ).fit(z)
        elif kind != "STAT":
            raise ValueError("Unknown model kind")
        return m

    def standardize(self, x, features):
        if tuple(features) != self.features:
            raise ValueError("Feature order mismatch")
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(features) or not np.isfinite(x).all():
            raise ValueError("Incomplete profile; no imputation")
        return (x - self.center) / self.scale

    def score(self, x, features):
        z = self.standardize(x, features)
        if not self.supported:
            return np.full(len(z), np.nan)
        if self.forest is not None:
            return -self.forest.score_samples(z)
        if self.covariance is not None:
            u = z - self.mean
            return np.einsum("ij,ji->i", u, np.linalg.solve(self.covariance, u.T))
        return np.abs(z).max(axis=1)


@dataclass
class EWMA:
    alpha: float
    value: float = 0.0
    age: int = 0
    last: int | None = None
    boundary: tuple | None = None

    def update(self, start, boundary, z):
        boundary = tuple(boundary)
        if self.last is not None and start <= self.last:
            raise ValueError("Non-increasing EWMA stream")
        if self.boundary != boundary or self.last is None or start != self.last + 60:
            self.value, self.age = 0.0, 0
        self.last, self.boundary = int(start), boundary
        if not np.isfinite(z):
            self.value, self.age = 0.0, 0
            return np.nan, 0
        self.value = self.alpha * float(z) + (1 - self.alpha) * self.value
        self.age += 1
        return abs(self.value), self.age

    def dump(self):
        return copy.deepcopy(self.__dict__)

    @classmethod
    def load(cls, state):
        state = copy.deepcopy(state)
        if state["boundary"] is not None:
            state["boundary"] = tuple(state["boundary"])
        return cls(**state)


def ewma_scores(frame, z, alpha, initial=None):
    state = EWMA.load(initial) if initial else EWMA(alpha)
    scores, ages = [], []
    for row, value in zip(frame.select(["start_s"] + BOUNDARY).iter_rows(), z, strict=True):
        score, age = state.update(row[0], row[1:], value)
        scores.append(score)
        ages.append(age)
    return np.array(scores), np.array(ages), state


@dataclass
class Persistence:
    """Two consecutive or two-in-three; one tolerated noncandidate never extends end."""

    method: str
    two_of_three: bool = False
    pending: dict | None = None
    completed: list = field(default_factory=list)
    emissions: list = field(default_factory=list)
    last: int | None = None
    boundary: tuple | None = None
    misses: int = 0

    def close(self, reason):
        if self.pending and self.pending["windows"] >= 2:
            e = copy.deepcopy(self.pending)
            e.update(
                censored=reason != "non_candidate",
                closure_reason=reason,
                status="open" if reason == "observation_end" else "closed",
            )
            e["candidate_duration_seconds"] = e["windows"] * 60
            e["span_duration_seconds"] = e["end_s"] - e["start_s"]
            e["duration_seconds"] = e["span_duration_seconds"]
            self.completed.append(e)
        self.pending = None
        self.misses = 0

    def update(self, start, boundary, score, threshold, available=True):
        boundary = tuple(boundary)
        if self.last is not None and start <= self.last:
            raise ValueError("Non-increasing event stream")
        if self.boundary != boundary or self.last is None or start != self.last + 60:
            self.close("boundary_or_gap")
        self.last, self.boundary = int(start), boundary
        if not available or threshold is None or not np.isfinite(score):
            self.close("unavailable")
            return
        if score <= threshold:
            self.misses += 1
            if not self.two_of_three or self.misses >= 2:
                self.close("non_candidate")
            return
        if self.pending is None:
            ident = "|".join(map(str, (*boundary, self.method, start)))
            self.pending = dict(zip(BOUNDARY, boundary, strict=True))
            self.pending.update(
                method=self.method,
                event_id=hashlib.sha256(ident.encode()).hexdigest()[:24],
                start_s=int(start),
                end_s=int(start) + 60,
                trigger_s=None,
                windows=0,
                max_score=float(score),
                threshold=float(threshold),
            )
        self.misses = 0
        e = self.pending
        e["windows"] += 1
        e["end_s"] = int(start) + 60
        e["max_score"] = max(e["max_score"], float(score))
        if e["windows"] == 2:
            e["trigger_s"] = int(start) + 60
            self.emissions.append({k: e[k] for k in ["event_id", "start_s", "trigger_s"]})

    def dump(self):
        return copy.deepcopy(self.__dict__)

    @classmethod
    def load(cls, state):
        state = copy.deepcopy(state)
        if state["boundary"] is not None:
            state["boundary"] = tuple(state["boundary"])
        return cls(**state)

    def snapshot(self):
        state = copy.deepcopy(self)
        state.close("observation_end")
        return state.completed


def eventize(frame, scores, threshold, method, two_of_three=False, initial=None):
    state = Persistence.load(initial) if initial else Persistence(method, two_of_three)
    for row, score in zip(frame.select(["start_s"] + BOUNDARY).iter_rows(), scores, strict=True):
        state.update(row[0], row[1:], score, threshold)
    return state

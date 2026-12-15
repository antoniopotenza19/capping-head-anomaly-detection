"""q99 locale e incertezza con ricampionamento per giorno."""

from __future__ import annotations

import numpy as np
import pandas as pd


class DayCalibration:
    """Taratura della soglia per macchina con pesi bilanciati per testina e giorno."""

    def __init__(self, frame: pd.DataFrame):
        """Valida gli score e indicizza giorni e testine per la taratura."""
        if frame.empty or frame[["day", "head", "score"]].isna().any().any():
            raise ValueError("Calibration needs nonempty complete day/head/score")
        self.frame = frame.sort_values("score", kind="stable").reset_index(drop=True)
        self.score = self.frame.score.to_numpy(float)
        if not np.isfinite(self.score).all() or (self.score < 0).any():
            raise ValueError("Invalid reconstruction/statistic score")
        self.day, self.days = pd.factorize(self.frame.day, sort=True)
        self.head, self.heads = pd.factorize(self.frame["head"], sort=True)
        self.cell_n = self.frame.groupby(["day", "head"]).score.transform("size").to_numpy(float)
        self.day_heads = self.frame.groupby("day")["head"].transform("nunique").to_numpy(float)

    def weights(self, policy="head", multiplicities=None):
        """Bilancia testine o coppie giorno-testina anche nei ricampionamenti."""
        if policy not in {"head", "day_head"}:
            raise ValueError("Unknown balancing policy")
        m = np.ones(len(self.days)) if multiplicities is None else np.asarray(multiplicities, float)
        if m.shape != (len(self.days),) or not np.isfinite(m).all() or (m < 0).any() or not m.sum():
            raise ValueError("Invalid day multiplicities")
        if policy == "day_head":
            return m[self.day] / (m.sum() * self.day_heads * self.cell_n)
        counts = np.bincount(self.head, weights=m[self.day], minlength=len(self.heads))
        present = (counts > 0).sum()
        return np.divide(
            m[self.day],
            present * counts[self.head],
            out=np.zeros(len(self.frame)),
            where=counts[self.head] > 0,
        )

    def threshold(self, policy="head", multiplicities=None, q=0.99):
        """Calcola il quantile pesato, q99 per default, senza usare le label."""
        if not 0 <= q <= 1:
            raise ValueError("Quantile outside [0,1]")
        w = self.weights(policy, multiplicities)
        positive = w > 0
        w, x = w[positive], self.score[positive]
        if multiplicities is None:
            return float(np.interp(q, (np.cumsum(w) - w / 2) / w.sum(), x))
        repeats = np.asarray(multiplicities)[self.day][positive]
        if (repeats != np.floor(repeats)).any():
            raise ValueError("Resampling requires integer day multiplicities")
        unit = w / repeats
        cumulative = np.cumsum(w)
        positions = np.column_stack((cumulative - w + unit / 2, cumulative - unit / 2))
        return float(np.interp(q, positions.ravel() / w.sum(), np.repeat(x, 2)))

    def diagnostics(self, policy="head", replicates=500, seed=42, q=0.99):
        """Stima incertezza per giorno e sensibilità all'omissione di un giorno."""
        if len(self.days) < 2:
            raise ValueError("Need at least two productive days for cluster diagnostics")
        random = np.random.default_rng(seed)
        values = []
        for _ in range(replicates):
            counts = np.bincount(
                random.integers(len(self.days), size=len(self.days)), minlength=len(self.days)
            )
            values.append(self.threshold(policy, counts, q))
        full = self.threshold(policy, q=q)
        lo, hi = np.quantile(values, [0.025, 0.975])
        leave = []
        for i, day in enumerate(self.days):
            m = np.ones(len(self.days))
            m[i] = 0
            t = self.threshold(policy, m, q)
            leave.append(
                {
                    "omitted_day": str(day),
                    "threshold": t,
                    "relative_change": (t / full - 1) if full > 0 else None,
                }
            )
        return {
            "threshold": full,
            "ci_low": float(lo),
            "ci_high": float(hi),
            "relative_ci_width": float((hi - lo) / full) if full > 0 else None,
            "productive_days": len(self.days),
            "anchors": len(self.frame),
            "heads": len(self.heads),
            "leave_one_day_out": leave,
            "bootstrap": values,
        }

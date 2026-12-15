"""Decisione sulla soglia salvata e output: score non equivale a guasto."""

from pathlib import Path

import numpy as np

from app.anomaly_detection.autoencoder.ensemble import FEATURES, KEY
from app.workspace.inference_store import digest


class ScoredDayWriter:
    """Conserva separatamente non valutabili, score e conteggi per testina."""

    def __init__(self, destination: Path):
        """Imposta la destinazione del job, senza aprire file storici."""
        self.destination = destination
        self.outputs = []

    def record(self, name, frame, *, csv=False):
        """Salva un artefatto della giornata e ne registra l'hash."""
        target = self.destination / name
        if csv:
            frame.to_csv(target, index=False)
        else:
            frame.to_parquet(target, index=False)
        self.outputs.append({"path": str(target), "sha256": digest(target)})

    def unscoreable(self, frame, current, finite):
        """Una riga non valutabile non diventa né normale né allarme."""
        part = frame.loc[~finite].copy()
        if not part.empty:
            part["sig1_scoreable"] = current.loc[~finite, "sig1_scoreable"]
            self.record("unscoreable.parquet", part)

    def score(self, frame, model, threshold):
        """Applica strettamente > soglia, senza ricalibrarla."""
        if frame.empty:
            return frame
        predicted = model.score(frame).drop(columns=["day", "anchor"])
        scored = frame.merge(predicted, on=list(KEY), validate="one_to_one")
        scored["threshold"] = threshold
        scored["alert"] = scored.score.gt(threshold)
        scored["cohort"] = np.where(scored.original_flag0_clean, "FLAG0", "FLAG1_OK_OR_MIXED")
        columns = [
            *KEY,
            "day",
            "cohort",
            *FEATURES,
            *("z_" + feature for feature in FEATURES),
            "score",
            "threshold",
            "alert",
        ]
        self.record("scores.parquet", scored[columns])
        counts = scored.groupby(["head", "cohort"], as_index=False).agg(
            windows=("alert", "size"), alerts=("alert", "sum")
        )
        self.record("head_summary.csv", counts, csv=True)
        return scored

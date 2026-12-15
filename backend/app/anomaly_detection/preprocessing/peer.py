"""Peer simultanei P1: stessa disponibilità in calibrazione e test."""

from __future__ import annotations

import numpy as np

from app.anomaly_detection.statistics.references import minimum_peer_count

from .production import ProductionPreprocessor
from .windows import peer_values


class PeerP1(ProductionPreprocessor):
    """Preprocessore che normalizza ogni testina rispetto ai peer P1 simultanei."""

    def _peers(self, frame, providers):
        """Calcola i peer P1 dai soli provider simultanei validi, anche durante FLAG1."""
        result = frame.copy()
        allowed = ~(frame.warmup | frame.boundary | frame.ambiguous)
        for feature in self.config.features:
            p = frame.copy()
            p["supported"] = (
                allowed & p[feature + "_count"].ge(p.minimum_readings) & np.isfinite(p[feature])
            )
            p["peer_allowed"] &= allowed
            peer, common, count = peer_values(
                p, feature, set(providers[feature]), minimum_peer_count(len(self.config.heads))
            )
            result["peer_" + feature] = peer
            result["common_" + feature] = common
            result["peers_" + feature] = count
            residual = result[feature].to_numpy(float) - peer
            residual[~p["supported"].to_numpy()] = np.nan
            result["residual_" + feature] = residual
        return result

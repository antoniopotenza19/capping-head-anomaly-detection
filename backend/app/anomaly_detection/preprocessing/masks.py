"""La regola sugli status esclude provider, non cancella bersagli di evaluation."""

from __future__ import annotations


def apply_mask(frame, excluded):
    """Esclude dai peer le testine indicate, mantenendole come bersagli."""
    result = frame.copy()
    result["excluded_head"] = result["head"].isin(excluded)
    result["peer_allowed"] &= ~result.excluded_head
    return result

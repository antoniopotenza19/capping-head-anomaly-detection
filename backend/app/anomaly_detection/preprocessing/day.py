"""Trasformazione P1 della giornata; nessuna nuova stima di centri o scale."""

from .masks import apply_mask
from .peer import PeerP1

KEY = ["machine", "head", "endpoint"]


def clean(frame):
    """Identifica FLAG0 pulito senza eliminare gli altri bersagli valutabili."""
    return (
        frame.fit_allowed
        & frame.flag0_rows.gt(0)
        & frame.flag1_rows.eq(0)
        & frame.own_ok.eq(frame.n)
        & ~frame.warmup
        & ~frame.boundary
        & ~frame.ambiguous
    )


def canonical(frame):
    """Unifica solo duplicati ambigui non valutabili, come nella run sorgente."""
    duplicate = frame.duplicated(KEY, keep=False)
    if duplicate.any():
        assert frame.loc[duplicate, "ambiguous"].all()
        assert not frame.loc[duplicate, "scoreable"].any()
        frame = frame.drop_duplicates(KEY, keep="first")
    return frame.reset_index(drop=True)


def transform_day(base_frame, state, excluded):
    """Applica lo stato salvato e i peer P1, mantenendo le identità target."""
    part = base_frame.copy()
    part["phase"] = "evaluation"
    part["minimum_readings"] = part["head"].map(state["minimum_readings"])
    part["original_flag0_clean"] = clean(part)
    return canonical(PeerP1.restore(state).transform(apply_mask(part, excluded)))


def sig1_providers(frame):
    """Provider simultanei OK, senza warmup, confini o ambiguità."""
    return (
        frame.peer_allowed.fillna(False).astype(bool)
        & frame.own_ok.eq(frame.n)
        & ~frame.warmup
        & ~frame.boundary
        & ~frame.ambiguous
    )

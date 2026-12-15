"""Frozen V3 weighting, common-core and temporal-support contracts."""

from __future__ import annotations

import copy
import random

import numpy as np
import pandas as pd
import torch

from app.ml.hierarchical_autoencoder import (
    DenseLayerNormAE,
    FittedAutoencoder,
    validate_matrix,
)


def hierarchical_weights(frame: pd.DataFrame) -> np.ndarray:
    """Equal machine mass, equal head mass within a machine, then equal rows."""
    if frame.empty or frame[["machine", "head"]].isna().any().any():
        raise ValueError("weights require nonempty machine/head identifiers")
    counts = frame.groupby(["machine", "head"])["head"].transform("size")
    heads = frame.groupby("machine")["head"].transform("nunique")
    weights = 1.0 / (frame.machine.nunique() * heads.to_numpy() * counts.to_numpy())
    np.testing.assert_allclose(weights.sum(), 1.0)
    return weights


def chronological_split(frame: pd.DataFrame, fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exact V2 split; reject insufficient heads rather than overlapping sets."""
    fits, validations = [], []
    for _, group in frame.sort_values(["machine", "head", "block_start_s"]).groupby(
        ["machine", "head"], sort=True
    ):
        if len(group) < 2:
            raise ValueError("head has insufficient chronological support")
        cut = max(1, min(len(group) - 1, int(np.floor(len(group) * fraction))))
        fits.append(group.iloc[:cut])
        validations.append(group.iloc[cut:])
    return pd.concat(fits, ignore_index=True), pd.concat(validations, ignore_index=True)


def common_core(
    fit: pd.DataFrame,
    columns: list[str],
    *,
    cutoff: float,
    epsilon: float,
    mad_factor: float,
) -> tuple[np.ndarray, list[dict]]:
    """Fit-only MAD references, deduplicated in time; one trim and one refit."""
    if fit.machine.nunique() != 1 or fit.empty:
        raise ValueError("common core must receive one nonempty machine fit")
    if (fit.groupby("block_start_s")[columns].nunique(dropna=False) > 1).any().any():
        raise ValueError("common context differs among simultaneous heads")
    unique = fit.drop_duplicates("block_start_s")
    retained = np.ones(len(fit), dtype=bool)
    references = []
    for column in columns:
        values = unique[column].to_numpy(float)
        center = float(np.median(values))
        scale = float(mad_factor * np.median(np.abs(values - center)))
        valid = bool(np.isfinite(values).all() and np.isfinite(scale) and scale > epsilon)
        count = 0
        if valid:
            central = values[np.abs((values - center) / scale) <= cutoff]
            count = len(central)
            center = float(np.median(central))
            scale = float(mad_factor * np.median(np.abs(central - center)))
            valid = bool(np.isfinite(scale) and scale > epsilon)
        retained &= (
            np.abs((fit[column].to_numpy(float) - center) / scale) <= cutoff
            if valid
            else np.zeros(len(fit), dtype=bool)
        )
        references.append(
            {
                "machine": fit.machine.iloc[0],
                "feature": column,
                "unique_times": len(unique),
                "retained_unique_times": count,
                "center": center if np.isfinite(center) else None,
                "scale": scale if np.isfinite(scale) else None,
                "valid": valid,
            }
        )
    return retained, references


def temporal_support(
    frame: pd.DataFrame, lengths: list[int], required_metadata: list[str]
) -> pd.DataFrame:
    """Timestamp-only upper bounds are never certified sequence support."""
    missing = sorted(set(required_metadata) - set(frame.columns))
    rows = []
    groups = ["machine", "head", "day", "split"]
    for (machine, split), scope in frame.groupby(["machine", "split"], sort=True):
        for length in lengths:
            disjoint = rolling = 0
            heads, days = set(), set()
            for (_, head, day, _), group in scope.groupby(groups, sort=True):
                ordered = group.sort_values("block_start_s")
                boundary = ordered.block_start_s.diff().ne(600)
                for column in required_metadata:
                    if column in ordered:
                        boundary |= ordered[column].ne(ordered[column].shift())
                for _, segment in ordered.groupby(boundary.cumsum()):
                    disjoint += len(segment) // length
                    rolling += max(0, len(segment) - length + 1)
                    if len(segment) >= length:
                        heads.add(head)
                        days.add(day)
            rows.append(
                {
                    "machine": machine,
                    "split": split,
                    "length": length,
                    "timestamp_upper_bound_disjoint": disjoint,
                    "timestamp_upper_bound_rolling": rolling,
                    "upper_bound_heads": len(heads),
                    "upper_bound_days": len(days),
                    "missing_metadata": ",".join(missing),
                    "certified_sequences": None if missing else disjoint,
                    "status": "N/D" if missing else "METADATA_PRESENT",
                }
            )
    return pd.DataFrame(rows)


def fit_weighted_autoencoder(
    training: np.ndarray,
    validation: np.ndarray,
    train_weights: np.ndarray,
    validation_weights: np.ndarray,
    *,
    hidden_dim: int,
    latent_dim: int,
    seed: int,
    learning_rate: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    min_delta: float,
) -> FittedAutoencoder:
    train = validate_matrix(training, name="training").copy()
    valid = validate_matrix(validation, name="validation").copy()
    if train.shape[1] != valid.shape[1]:
        raise ValueError("training and validation widths differ")
    for weights, values in ((train_weights, train), (validation_weights, valid)):
        if len(weights) != len(values) or not np.isfinite(weights).all() or not (weights > 0).all():
            raise ValueError("invalid weights")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model = DenseLayerNormAE(train.shape[1], hidden_dim, latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    tensor = torch.from_numpy(train)
    vt = torch.from_numpy(valid)
    wt = torch.tensor(train_weights / np.mean(train_weights), dtype=torch.float32)
    vw = torch.tensor(validation_weights / np.sum(validation_weights), dtype=torch.float32)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(tensor, wt),
        batch_size=min(batch_size, len(tensor)),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    best_state, best_epoch, stale = None, 0, 0
    best_loss = float("inf")
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        loss_sum, count = 0.0, 0
        for batch, weights in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(batch) - batch).square().mean(dim=1) * weights).mean()
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch)
            count += len(batch)
        model.eval()
        with torch.no_grad():
            valid_loss = float(((model(vt) - vt).square().mean(dim=1) * vw).sum())
        if not np.isfinite(valid_loss):
            raise ValueError("non-finite validation loss")
        history.append(
            {"epoch": epoch, "training_loss": loss_sum / count, "validation_loss": valid_loss}
        )
        if valid_loss < best_loss - min_delta:
            best_loss, best_epoch, stale = valid_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise ValueError("no finite checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    return FittedAutoencoder(model, history, best_epoch, best_loss)

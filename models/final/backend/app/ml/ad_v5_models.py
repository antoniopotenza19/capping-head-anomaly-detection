"""Own-head AE alignment. No data access, peer inputs, calibration or event selection."""

from __future__ import annotations

import copy
import random

import numpy as np
import torch
from sklearn.neural_network import MLPRegressor

from app.ml.ad_v3_core import BOUNDARY
from app.ml.temporal_models import TemporalAE, balanced_weights, reconstruct

FEATURES = ("sig1_median", "switch_median", "switch_mad")
LENGTH = 4


def sequence_indices(frame, finite=None, length=LENGTH):
    """Indices of backward-looking sequences; every identity and phase is a boundary."""
    finite = np.ones(len(frame), bool) if finite is None else np.asarray(finite, bool)
    rows = list(frame.select(["start_s"] + BOUNDARY).iter_rows())
    result, age = [], 0
    for i, row in enumerate(rows):
        continuous = i > 0 and row[0] == rows[i - 1][0] + 60 and row[1:] == rows[i - 1][1:]
        age = age + 1 if continuous and finite[i] else int(finite[i])
        if age >= length:
            result.append(list(range(i - length + 1, i + 1)))
    return np.asarray(result, dtype=np.int64).reshape(-1, length)


def disjoint_count(indices):
    last, count = -1, 0
    for row in indices:
        if row[0] > last:
            count += 1
            last = row[-1]
    return count


def support(frame, indices, training=True):
    days = len(set(frame["day"].to_numpy()[indices[:, -1]])) if len(indices) else 0
    disjoint = disjoint_count(indices)
    required = {"disjoint": 1000 if training else 100, "days": 14 if training else 7}
    return {
        "supported": disjoint >= required["disjoint"] and days >= required["days"],
        "windows": len(frame),
        "sequences": len(indices),
        "disjoint_sequences": disjoint,
        "days": days,
        "minimum": required,
    }


def dense_fit(x, validation, cfg):
    model = MLPRegressor(
        hidden_layer_sizes=(6, 2, 6),
        activation="tanh",
        solver="adam",
        alpha=0.0001,
        learning_rate_init=0.001,
        batch_size=512,
        max_iter=1,
        shuffle=False,
        random_state=cfg["seed"],
    )
    rng = np.random.default_rng(cfg["seed"])
    best, best_loss, stale, history = None, np.inf, 0, []
    for epoch in range(80):
        order = rng.permutation(len(x))
        model.partial_fit(x[order], x[order])
        train_loss = float(np.mean((model.predict(x) - x) ** 2))
        val_loss = float(np.mean((model.predict(validation) - validation) ** 2))
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError("Nonfinite AE loss")
        history.append(
            {"epoch": epoch + 1, "training_loss": train_loss, "validation_loss": val_loss}
        )
        if val_loss < best_loss - 1e-6:
            best, best_loss, stale = copy.deepcopy(model), val_loss, 0
        else:
            stale += 1
        if stale >= 8:
            break
    return best, history


def temporal_fit(x, validation, days, val_days, cfg):
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model = TemporalAE(LENGTH, channels=cfg.get("channels", 3), latent=3)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    weights = balanced_weights(np.repeat("own_head", len(days)), days)
    vw = balanced_weights(np.repeat("own_head", len(val_days)), val_days)
    generator = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.WeightedRandomSampler(
        weights, len(x), replacement=True, generator=generator
    )
    tx = torch.from_numpy(x.astype(np.float32))
    tv = torch.from_numpy(validation.astype(np.float32))
    loader = torch.utils.data.DataLoader(tx, batch_size=128, sampler=sampler)
    best, best_loss, stale, history = None, np.inf, 0, []
    for epoch in range(50):
        model.train()
        total = 0.0
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            loss = (model(batch) - batch).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite temporal loss")
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            losses = np.concatenate(
                [(model(b) - b).square().mean(dim=(1, 2)).numpy() for b in tv.split(1024)]
            )
        val_loss = float(losses @ vw)
        history.append(
            {"epoch": epoch + 1, "training_loss": total / len(x), "validation_loss": val_loss}
        )
        if val_loss < best_loss - 1e-6:
            best, best_loss, stale = copy.deepcopy(model.state_dict()), val_loss, 0
        else:
            stale += 1
        if stale >= 5:
            break
    model.load_state_dict(best)
    model.eval()
    return model, history


def temporal_predict(model, z, indices):
    scores = np.full(len(z), np.nan)
    full_loss = np.full(len(z), np.nan)
    if not len(indices):
        return scores, full_loss, np.empty((0, LENGTH, z.shape[1]))
    observed = z[indices]
    recovered = reconstruct(model, observed)
    errors = (observed - recovered.astype(np.float64)) ** 2
    scores[indices[:, -1]] = errors[:, -1].mean(axis=1)
    full_loss[indices[:, -1]] = errors.mean(axis=(1, 2))
    return scores, full_loss, recovered

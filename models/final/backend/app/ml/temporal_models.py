"""Compact Conv1D and weighted sequential PCA; last-window reconstruction only."""

from __future__ import annotations

import copy
import random

import numpy as np
import torch
from torch import nn


class TemporalAE(nn.Module):
    def __init__(self, length: int, channels: int = 2, latent: int = 3):
        super().__init__()
        if length not in (4, 8, 16):
            raise ValueError("Unsupported sequence length")
        self.length = length
        self.encoder = nn.Sequential(
            nn.Conv1d(channels, 16, 3, 2, 1),
            nn.ReLU(),
            nn.Conv1d(16, 8, 3, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(8 * (length // 4), latent),
        )
        self.expand = nn.Linear(latent, 8 * (length // 4))
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(8, 16, 4, 2, 1), nn.ReLU(), nn.ConvTranspose1d(16, channels, 4, 2, 1)
        )

    def forward(self, x):
        z = self.encoder(x.transpose(1, 2))
        y = self.expand(z).reshape(-1, 8, self.length // 4)
        return self.decoder(y).transpose(1, 2)


def balanced_weights(heads, days):
    cells = np.array([f"{h}:{d}" for h, d in zip(heads, days, strict=True)])
    _, inverse, counts = np.unique(cells, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    return weights / weights.sum()


def fit_ae(x, validation, weights, validation_weights, seed, cfg):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model = TemporalAE(x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    tx = torch.from_numpy(x.astype(np.float32))
    tv = torch.from_numpy(validation.astype(np.float32))
    generator = torch.Generator().manual_seed(seed)
    # Balanced stochastic batches: each head-day has equal expected mass.
    sampler = torch.utils.data.WeightedRandomSampler(
        weights, len(x), replacement=True, generator=generator
    )
    loader = torch.utils.data.DataLoader(tx, batch_size=cfg["batch_size"], sampler=sampler)
    best, best_loss, stale, history = None, np.inf, 0, []
    for epoch in range(cfg["max_epochs"]):
        model.train()
        train_sum, n = 0.0, 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = (model(batch) - batch).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            train_sum += loss.item() * len(batch)
            n += len(batch)
        model.eval()
        val_loss = []
        with torch.no_grad():
            for b in tv.split(1024):
                val_loss.extend((model(b) - b).square().mean(dim=(1, 2)).tolist())
        measured = float(np.dot(val_loss, validation_weights))
        if not np.isfinite(measured):
            raise ValueError("Nonfinite validation loss")
        history.append(
            {"epoch": epoch + 1, "training_loss": train_sum / n, "validation_loss": measured}
        )
        if measured < best_loss - cfg["min_delta"]:
            best_loss, stale = measured, 0
            best = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= cfg["patience"]:
            break
    model.load_state_dict(best)
    model.eval()
    return model, history


def reconstruct(model, x):
    if not np.isfinite(x).all() or np.max(np.abs(x)) > np.finfo(np.float32).max:
        raise ValueError("Inference input not representable in float32")
    model.eval()
    with torch.no_grad():
        return np.concatenate(
            [model(b).numpy() for b in torch.from_numpy(x.astype(np.float32)).split(2048)]
        )


def fit_pca(x, weights, components=3):
    flat = x.reshape(len(x), -1).astype(np.float64)
    mean = np.average(flat, axis=0, weights=weights)
    centered = flat - mean
    _, singular, axes = np.linalg.svd(centered * np.sqrt(weights[:, None]), full_matrices=False)
    eigenvalues, vectors = singular**2, axes.T
    tolerance = np.finfo(np.float64).eps * flat.shape[1] * max(float(eigenvalues[0]), 0)
    rank = int((eigenvalues > tolerance).sum())
    k = min(components, rank, flat.shape[1] - 1)
    if k == 0:
        raise ValueError("PCA training rank zero")
    return {
        "mean": mean.tolist(),
        "components": vectors[:, :k].T.tolist(),
        "eigenvalues": eigenvalues.tolist(),
        "rank": rank,
        "k": k,
        "rank_tolerance": tolerance,
        "selected_on": "training_only",
    }


def reconstruct_pca(model, x):
    flat = x.reshape(len(x), -1)
    center, axes = np.array(model["mean"]), np.array(model["components"])
    return (((flat - center) @ axes.T) @ axes + center).reshape(x.shape)


def last_score(x, reconstructed):
    if not np.isfinite(x).all() or not np.isfinite(reconstructed).all():
        raise ValueError("Nonfinite reconstruction")
    errors = (x[:, -1, :].astype(np.float64) - reconstructed[:, -1, :]) ** 2
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite reconstruction errors")
    return errors.mean(axis=1), errors

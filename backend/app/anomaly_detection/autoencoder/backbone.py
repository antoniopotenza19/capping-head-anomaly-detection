"""Ricostruzione densa 4–8–2–8–4: GELU e LayerNorm nello spazio nascosto."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


class DenseLayerNormAE(nn.Module):
    """Dense reconstruction model with LayerNorm only in hidden space."""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        """Costruisce encoder e decoder con LayerNorm e GELU nello spazio nascosto."""
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Comprimi e ricostruisci le feature senza cambiare il backbone."""
        return self.decoder(self.encoder(values))


@dataclass(frozen=True)
class FittedAutoencoder:
    """Autoencoder addestrato con storia delle epoche e miglior loss di validazione."""

    model: DenseLayerNormAE
    history: list[dict[str, float | int]]
    best_epoch: int
    best_validation_loss: float


def validate_matrix(values: np.ndarray, *, name: str) -> np.ndarray:
    """Converte in float32 e rifiuta matrici vuote o non finite."""
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1]:
        raise ValueError(f"{name} must be a non-empty 2D matrix")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains non-finite values")
    return matrix


def fit_autoencoder(
    training: np.ndarray,
    validation: np.ndarray,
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
    """Fit with deterministic batches and restore the best validation epoch."""

    train = validate_matrix(training, name="training")
    valid = validate_matrix(validation, name="validation")
    if train.shape[1] != valid.shape[1]:
        raise ValueError("training and validation widths differ")
    if not 0 < latent_dim < hidden_dim:
        raise ValueError("latent_dim must be positive and smaller than hidden_dim")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    model = DenseLayerNormAE(train.shape[1], hidden_dim, latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    tensor = torch.from_numpy(train)
    validation_tensor = torch.from_numpy(valid)
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        tensor,
        batch_size=min(batch_size, len(tensor)),
        shuffle=True,
        generator=generator,
    )

    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    best_epoch = 0
    stale = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        loss_sum = 0.0
        rows = 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = (model(batch) - batch).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch)
            rows += len(batch)
        model.eval()
        with torch.no_grad():
            validation_loss = float(
                (model(validation_tensor) - validation_tensor).square().mean().item()
            )
        history.append(
            {
                "epoch": epoch,
                "training_loss": loss_sum / rows,
                "validation_loss": validation_loss,
            }
        )
        if validation_loss < best_loss - min_delta:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise ValueError("training produced no finite checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    return FittedAutoencoder(model, history, best_epoch, best_loss)


def reconstruction_errors(
    model: DenseLayerNormAE,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Restituisce errore quadratico medio e contributi per coordinata."""
    matrix = validate_matrix(values, name="inference")
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in torch.from_numpy(matrix).split(2048):
            chunks.append(model(batch).numpy())
    reconstructed = np.concatenate(chunks)
    squared = np.square(matrix.astype(np.float64) - reconstructed.astype(np.float64))
    return squared.mean(axis=1), squared

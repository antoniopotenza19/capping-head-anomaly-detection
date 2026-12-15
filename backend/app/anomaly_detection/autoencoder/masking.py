"""Maschera, loss e training self-supervised; bersagli originali mai modificati."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from app.anomaly_detection.autoencoder.backbone import (
    DenseLayerNormAE,
    FittedAutoencoder,
    validate_matrix,
)


@dataclass(frozen=True)
class MaskedTrainingConfig:
    """Ricetta del training mascherato: architettura 4-8-2-8-4, maschera e ottimizzazione."""

    seed: int = 42
    hidden_dim: int = 8
    latent_dim: int = 2
    masked_features: int = 1
    clean_fraction: float = 0.25
    visible_loss_weight: float = 0.1
    augmentation_std: float = 0.0
    learning_rate: float = 0.001
    batch_size: int = 128
    max_epochs: int = 60
    patience: int = 8
    min_delta: float = 1e-6

    def __post_init__(self):
        """Valida maschere, augmentation, architettura e parametri di ottimizzazione."""
        if not 0 <= self.clean_fraction < 1 or self.masked_features < 1:
            raise ValueError("Invalid masking policy")
        if not np.isfinite(self.augmentation_std) or self.augmentation_std < 0:
            raise ValueError("Invalid augmentation")
        if not 0 <= self.visible_loss_weight <= 1:
            raise ValueError("Invalid visible loss weight")
        if min(self.batch_size, self.max_epochs, self.patience) < 1:
            raise ValueError("Invalid training support")
        if not 0 < self.latent_dim < self.hidden_dim:
            raise ValueError("Invalid backbone dimensions")
        if (
            not np.isfinite([self.learning_rate, self.min_delta]).all()
            or self.learning_rate <= 0
            or self.min_delta < 0
        ):
            raise ValueError("Invalid optimization policy")


class MaskedDenseLayerNormAE(DenseLayerNormAE):
    """Numeric features are tokens; mask identity is explicit, not a fake missing value.

    This is not a Transformer. Backbone stays 4-8-2-8-4 for CORE4, with new
    mask parameters requiring a new checkpoint/version, not old weight reuse.
    """

    def __init__(self, input_dim=4, hidden_dim=8, latent_dim=2):
        """Aggiunge token appresi e proiezione della maschera al backbone invariato."""
        super().__init__(input_dim, hidden_dim, latent_dim)
        self.mask_values = nn.Parameter(torch.zeros(input_dim))
        self.mask_projection = nn.Linear(input_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.mask_projection.weight)

    def forward(self, values, mask=None):
        """Sostituisce le feature nascoste e rende esplicita la loro maschera."""
        if mask is None:
            mask = torch.zeros_like(values, dtype=torch.bool)
        if mask.shape != values.shape or mask.dtype != torch.bool:
            raise ValueError("Invalid feature mask")
        corrupted = torch.where(mask, self.mask_values.unsqueeze(0), values)
        hidden = self.encoder[0](corrupted) + self.mask_projection(mask.to(values.dtype))
        return self.decoder(self.encoder[1:](hidden))


def training_view(values, config, *, mask_generator, noise_generator):
    """Original target never mutated; artificial corruption is training-only."""
    if values.ndim != 2 or not torch.isfinite(values).all():
        raise ValueError("Training views require complete finite matrices")
    if config.masked_features >= values.shape[1]:
        raise ValueError("At least one feature must remain observed")
    mask = torch.zeros_like(values, dtype=torch.bool)
    choices = torch.rand(values.shape, generator=mask_generator).argsort(dim=1)
    mask.scatter_(1, choices[:, : config.masked_features], True)
    clean = torch.rand(len(values), generator=mask_generator) < config.clean_fraction
    mask[clean] = False
    augmented = values.clone()
    if config.augmentation_std:
        noise = torch.randn(values.shape, generator=noise_generator, dtype=values.dtype)
        augmented += noise * config.augmentation_std * ~mask
    return augmented, mask


def reconstruction_objective(prediction, original, mask, visible_weight):
    """Pesa ricostruzione mascherata e visibile, preservando il bersaglio originale."""
    squared = (prediction - original).square()
    # Rows without a mask use the ordinary mean over all input features.
    masked = (squared * mask).sum(1) / mask.sum(1).clamp_min(1)
    visible = (squared * ~mask).sum(1) / (~mask).sum(1).clamp_min(1)
    return torch.where(mask.any(1), masked + visible_weight * visible, squared.mean(1))


def fit_masked_autoencoder(
    training, validation, train_weights, validation_weights, config: MaskedTrainingConfig
) -> FittedAutoencoder:
    """Validation is real, unmasked and unaugmented; restore its best checkpoint."""
    train = validate_matrix(training, name="training").copy()
    valid = validate_matrix(validation, name="validation").copy()
    if train.shape[1] != valid.shape[1] or config.masked_features >= train.shape[1]:
        raise ValueError("Invalid feature dimensions/masking")
    weights = []
    for w, values in [(train_weights, train), (validation_weights, valid)]:
        w = np.asarray(w, dtype=float)
        if w.ndim != 1 or len(w) != len(values) or not np.isfinite(w).all() or not (w > 0).all():
            raise ValueError("Invalid balancing weights")
        weights.append(w)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model = MaskedDenseLayerNormAE(train.shape[1], config.hidden_dim, config.latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    wt = torch.tensor(weights[0] / weights[0].mean(), dtype=torch.float32)
    vw = torch.tensor(weights[1] / weights[1].sum(), dtype=torch.float32)
    vt = torch.from_numpy(valid)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(train), wt),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    mask_generator = torch.Generator().manual_seed(config.seed + 100)
    noise_generator = torch.Generator().manual_seed(config.seed + 200)
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total, count = 0.0, 0
        for original, w in loader:
            augmented, mask = training_view(
                original, config, mask_generator=mask_generator, noise_generator=noise_generator
            )
            optimizer.zero_grad(set_to_none=True)
            loss = (
                reconstruction_objective(
                    model(augmented, mask), original, mask, config.visible_loss_weight
                )
                * w
            ).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(original)
            count += len(original)
        # Early stopping measures reconstruction on the intact validation rows.
        model.eval()
        with torch.no_grad():
            validation_loss = float(((model(vt) - vt).square().mean(1) * vw).sum())
        if not np.isfinite(validation_loss):
            raise ValueError("Nonfinite validation loss")
        history.append(
            {"epoch": epoch, "training_loss": total / count, "validation_loss": validation_loss}
        )
        if validation_loss < best_loss - config.min_delta:
            best_loss, best_epoch, stale = validation_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is None:
        raise ValueError("No finite checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    return FittedAutoencoder(model, history, best_epoch, best_loss)

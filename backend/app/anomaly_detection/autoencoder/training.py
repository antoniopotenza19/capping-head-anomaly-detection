"""Training esplicito separato dall'inferenza; non attiva automaticamente nuovi pesi."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from app.workspace.artifact_checks import output_manifest, verify_pinned_files
from app.workspace.inference_store import write_json
from app.workspace.pipeline_config import PipelineSettings

from .dataset import PreparedTrainingDataset


class MaskedTrainingRunner:
    """Addestra i seed configurati con la ricetta mascherata, senza modificarla."""

    def fit(self, plan: dict, settings: PipelineSettings, output: Path) -> None:
        # Verify before importing frozen scientific dependencies.
        """Train configured seeds with the unchanged masked recipe."""
        verify_pinned_files(
            plan["profile"]["pinned"], "Dipendenza modificata dopo il piano di training."
        )
        # Ordine originale dei tre import computazionali.
        # isort: off
        from app.anomaly_detection.statistics.weights import hierarchical_weights
        from app.anomaly_detection.autoencoder.masking import (
            MaskedTrainingConfig,
            fit_masked_autoencoder,
        )
        from app.anomaly_detection.autoencoder.ensemble import MaskedEnsemble, matrix

        # isort: on

        fit, validation, population = PreparedTrainingDataset().load(plan, settings)
        rules = settings.training
        models, histories = {}, {}
        recipe = {
            key: getattr(rules, key)
            for key in (
                "batch_size",
                "max_epochs",
                "patience",
                "learning_rate",
                "min_delta",
                "augmentation_std",
            )
        }
        write_json(output / "POPULATION.json", {"rows": population})
        for seed in settings.model.seeds:
            write_json(output / "STATUS.json", {"status": "TRAINING", "seed": seed})
            training_config = MaskedTrainingConfig(seed=seed, **recipe)
            fitted = fit_masked_autoencoder(
                matrix(fit),
                matrix(validation),
                hierarchical_weights(fit),
                hierarchical_weights(validation),
                training_config,
            )
            models[seed] = fitted.model
            histories[seed] = {
                "config": asdict(training_config),
                "best_epoch": fitted.best_epoch,
                "best_validation_loss": fitted.best_validation_loss,
                "epochs": fitted.history,
            }
        MaskedEnsemble(models, tuple(rules.donors), histories).save(output / "models/E_R1")
        write_json(output / "STATUS.json", {"status": "COMPLETE_TRAINING_REQUIRES_CALIBRATION"})
        outputs = output_manifest((path for path in output.rglob("*") if path.is_file()), output)
        write_json(
            output / "COMPLETE.json",
            {
                "status": "COMPLETE_TRAINING_REQUIRES_CALIBRATION",
                "outputs": outputs,
                "active_model_changed": False,
                "thresholds_reused": False,
                "calibration_required": True,
            },
        )

"""Adattatori workspace per dataset e training, caricati su richiesta."""


def __getattr__(name):
    """Non importa la rete all'avvio delle API."""
    if name == "MaskedTrainingRunner":
        from app.anomaly_detection.autoencoder.training import MaskedTrainingRunner

        return MaskedTrainingRunner
    if name == "PreparedTrainingDataset":
        from app.anomaly_detection.autoencoder.dataset import PreparedTrainingDataset

        return PreparedTrainingDataset
    raise AttributeError(name)

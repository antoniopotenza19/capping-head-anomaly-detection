"""Editable application policy, separate from immutable scientific manifests."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FINAL_MODEL_DISPLAY_NAME = "Autoencoder condiviso con compensazione comune limitata"
CURRENT_PROFILE_DISPLAY_NAME = "Storico della testina con compensazione comune limitata"
ARCHITECTURE_DISPLAY_NAME = "Autoencoder denso mascherato 4–8–2–8–4"


class Section(BaseModel):
    """Base of every settings section: unknown keys are rejected, `_comment` is allowed."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    comment: str = Field("", alias="_comment", max_length=1000)

    @field_validator("*", mode="after")
    @classmethod
    def valid_calendar_day(cls, value, info):
        """Reject impossible calendar dates in configured filters."""
        if info.field_name in {"start_day", "end_day", "through_day"} and value:
            datetime.strptime(value, "%Y%m%d")
        return value


class TrainingSettings(Section):
    """Options for an explicit new training: donor machines, period and optimiser."""

    donors: list[Literal["M0", "M1", "M2", "M5"]] = ["M0", "M1", "M2", "M5"]
    prepared_root: str = ""
    batch_size: int = Field(512, ge=1, le=65536)
    max_epochs: int = Field(60, ge=1, le=10000)
    patience: int = Field(8, ge=1, le=10000)
    learning_rate: float = Field(0.001, gt=0, le=1, allow_inf_nan=False)
    min_delta: float = Field(1e-6, ge=0, le=1, allow_inf_nan=False)
    augmentation_std: float = Field(0, ge=0, le=1, allow_inf_nan=False)
    central_cutoff: Literal[3.5] = 3.5
    minimum_rows_per_machine: int = Field(1000, ge=1000)
    minimum_validation_rows_per_machine: int = Field(1, ge=1)
    # Date filters may shorten prepared datasets; they never select raw or blind data.
    start_day: str = Field("", pattern=r"^(|\d{8})$")
    end_day: str = Field("", pattern=r"^(|\d{8})$")


class InferenceSettings(Section):
    """Options for inference: machines, last day and per-job limits."""

    machines: list[Literal["M0", "M1", "M2", "M4", "M5"]] = ["M0", "M1", "M2", "M4", "M5"]
    through_day: str = Field("", pattern=r"^(|\d{8})$")
    minimum_file_age_seconds: int = Field(120, ge=120, le=86400)
    max_days_per_job: int = Field(30, ge=1, le=365)


class ProductionSettings(Section):
    """Opt-in scope for new data after the frozen period; disabled by default."""

    enabled: bool = False
    machines: list[Literal["M0", "M1", "M2", "M4", "M5"]] = Field(default_factory=list)
    start_day: str = Field("", pattern=r"^(|\d{8})$")
    end_day: str = Field("", pattern=r"^(|\d{8})$")
    confirmed_compatible: bool = False

    @model_validator(mode="after")
    def check_authorization(self) -> ProductionSettings:
        """Require an explicit compatible operating scope before enabling new data."""
        if self.enabled and (
            not self.machines or not self.start_day or not self.end_day
            or not self.confirmed_compatible
        ):
            raise ValueError("Seleziona le macchine, il periodo e conferma la compatibilità.")
        if self.start_day and self.end_day and self.start_day > self.end_day:
            raise ValueError("La fine del periodo deve seguire l'inizio.")
        return self


class ModelSettings(Section):
    """Fixed identity of model G; every field accepts only the frozen value."""

    profile: Literal["sig1_history_guard_G_v1"] = "sig1_history_guard_G_v1"
    features: tuple[
        Literal["Signal1"], Literal["Signal2"], Literal["Signal3"], Literal["Signal4"]
    ] = ("Signal1", "Signal2", "Signal3", "Signal4")
    seeds: tuple[Literal[42], Literal[2026], Literal[7]] = (42, 2026, 7)
    architecture: Literal["masked_dense_layernorm_4_8_2_8_4"] = "masked_dense_layernorm_4_8_2_8_4"
    threshold: Literal["saved_machine_q99"] = "saved_machine_q99"


class PipelineSettings(Section):
    """Complete workspace configuration saved in the local state."""

    version: Literal[1] = 1
    model: ModelSettings = Field(default_factory=ModelSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    inference: InferenceSettings = Field(default_factory=InferenceSettings)
    production: ProductionSettings = Field(default_factory=ProductionSettings)

    def serialized(self) -> dict:
        """Return the single JSON representation used by config, plans and jobs."""
        return self.model_dump(by_alias=True, mode="json")


def require_plan_configuration(plan: dict, config: dict, message: str) -> PipelineSettings:
    """Validate current settings and reject plans prepared for another configuration."""
    settings = PipelineSettings.model_validate(config["pipeline"])
    planned_settings = PipelineSettings.model_validate(plan["settings"])
    if planned_settings != settings or plan["paths"] != config["paths"]:
        raise ValueError(message)
    return settings


def default_settings() -> dict:
    """Build documented defaults without changing scientific freezes."""
    settings = PipelineSettings().serialized()
    settings["_comment"] = "Configurazione applicativa. Non modifica i freeze delle run storiche."
    settings["model"]["_comment"] = (
        "Modello finale scelto dall'utente. G conserva i limiti scientifici documentati; "
        "nessuna accuratezza certificata."
    )
    settings["training"]["_comment"] = (
        "Nuovo fit separato, solo su parquet preparati G (FLAG0). "
        "Vuoto = preparati della run sorgente. Non ricalibra e non sostituisce il modello attivo."
    )
    settings["inference"]["_comment"] = (
        "Soli dati successivi al cursore per macchina. through_day vuoto = ultimo giorno "
        "disponibile entro i limiti sigillati; nessun bypass blind/unità."
    )
    return settings

"""Validated HTTP request bodies, independent of route handlers."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.workspace.pipeline_config import PipelineSettings


class PathsBody(BaseModel):
    """Request body that saves the configured folders for one config revision."""

    model_config = ConfigDict(extra="forbid")
    paths: dict[str, str]
    revision: int


class RawFolderBody(BaseModel):
    """Request body that sets the raw data folder (shared archive or one machine)."""

    model_config = ConfigDict(extra="forbid")
    folder: str = Field(min_length=1, max_length=4096)
    revision: int = Field(ge=0)


class ReplayBody(BaseModel):
    """Request body for an archive replay: optional machine and date interval."""

    model_config = ConfigDict(extra="forbid")
    machine: Literal["M0", "M1", "M2", "M4", "M5"] | None = None
    start: date | None = None
    end: date | None = None

    @model_validator(mode="after")
    def check_period(self):
        """Require a chronological interval when both dates are supplied."""
        if self.start and self.end and self.start > self.end:
            raise ValueError("La data iniziale deve precedere la data finale.")
        return self


class SettingsBody(BaseModel):
    """Request body that saves pipeline settings for one config revision."""

    model_config = ConfigDict(extra="forbid")
    pipeline: PipelineSettings
    revision: int


class StartBody(BaseModel):
    """Request body that starts a planned inference after explicit acknowledgement."""

    model_config = ConfigDict(extra="forbid")
    plan_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    acknowledge_diagnostic: bool

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SourceKind(StrEnum):
    FILE = "file"
    APPLICATION = "application"
    DEVICE_INPUT = "device_input"
    DEVICE_OUTPUT = "device_output"
    SYSTEM_MIX = "system_mix"
    DERIVED_CHANNEL = "derived_channel"


class CaptureKind(StrEnum):
    APPLICATION = "application"
    DEVICE_INPUT = "device_input"
    DEVICE_OUTPUT = "device_output"
    SYSTEM_MIX = "system_mix"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class EngineName(StrEnum):
    DEMO = "demo"
    FASTER_WHISPER = "faster-whisper"
    WHISPER_CLI = "whisper-cli"


def _required_trimmed(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("value cannot be blank")
    return cleaned


class CreateSessionRequest(BaseModel):
    title: str = Field(min_length=1, max_length=160)

    _trim_title = field_validator("title")(_required_trimmed)


class UpdateSessionRequest(BaseModel):
    title: str = Field(min_length=1, max_length=160)

    _trim_title = field_validator("title")(_required_trimmed)


class TranscribeRequest(BaseModel):
    engine: EngineName = EngineName.DEMO
    model: str = Field(default="small", min_length=1, max_length=200)
    language: str | None = Field(default=None, max_length=32)
    playback_rate: float = Field(default=1.0, ge=0.25, le=8.0)
    normalize_speed: bool = True
    diarize: bool = False
    vad_filter: bool = True
    compute_type: str = Field(default="auto", min_length=1, max_length=80)
    device: str = Field(default="auto", min_length=1, max_length=80)
    initial_prompt: str | None = Field(default=None, max_length=4000)
    chunk_duration_seconds: int = Field(default=900, ge=30, le=7200)
    chunk_overlap_seconds: int = Field(default=10, ge=0, le=1800)
    max_chunk_attempts: int = Field(default=2, ge=1, le=20)
    resume: bool = True
    retry_failed: bool = False
    force_new_lineage: bool = False
    allow_manual_overwrite: bool = False
    overwrite_revision: str | None = Field(default=None, min_length=64, max_length=64)

    @field_validator("chunk_overlap_seconds")
    @classmethod
    def validate_overlap(cls, value: int, info: Any) -> int:
        duration = int(info.data.get("chunk_duration_seconds", 900))
        if value * 2 >= duration:
            raise ValueError("chunk overlap must be less than half the chunk duration")
        return value

    @field_validator("model", "compute_type", "device")
    @classmethod
    def trim_required_options(cls, value: str) -> str:
        return _required_trimmed(value)

    @field_validator("language", "initial_prompt")
    @classmethod
    def trim_optional_options(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator(
        "normalize_speed", "diarize", "vad_filter", "resume", "retry_failed",
        "force_new_lineage", "allow_manual_overwrite", mode="before"
    )
    @classmethod
    def require_boolean_options(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("boolean options must be JSON booleans")
        return value


class UpdateSegmentRequest(BaseModel):
    text: str = Field(min_length=0, max_length=50_000)
    speaker: str | None = Field(default=None, max_length=80)

    @field_validator("speaker")
    @classmethod
    def trim_speaker(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class CaptureStartRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=160)
    mode: CaptureKind
    process_id: int | None = Field(default=None, ge=1)
    device_id: str | None = Field(default=None, max_length=4096)
    include_process_tree: bool = True
    exclude_process: bool = False
    playback_rate: float = Field(default=1.0, ge=0.25, le=8.0)

    @field_validator("session_id", "name")
    @classmethod
    def trim_required_fields(cls, value: str) -> str:
        return _required_trimmed(value)

    @field_validator("device_id")
    @classmethod
    def trim_device_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class RecordModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str


class HealthResponse(BaseModel):
    status: str
    version: str
    capabilities: dict[str, Any]

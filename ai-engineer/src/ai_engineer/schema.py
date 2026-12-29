"""Strict Pydantic schemas for German clinical note extraction."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MedicationStatus = Literal["active", "stopped", "prescribed", "uncertain"]


class ClinicalNoteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    language: str
    text: str


class Medication(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, description="Medication name as stated in the note.")
    dose: str | None = Field(
        default=None,
        description="Dose exactly as stated, or null if missing, illegible, or uncertain.",
    )
    status: MedicationStatus = Field(
        ...,
        description="Medication status: active, stopped, prescribed, or uncertain.",
    )

    @field_validator("dose")
    @classmethod
    def reject_uncertain_dose(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if "?" in stripped or "unklar" in stripped.lower() or "uncertain" in stripped.lower():
            raise ValueError(
                f"Uncertain dose '{value}' must be null (None), with the uncertainty noted in uncertainty_flags."
            )
        return stripped


class ClinicalNoteExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symptoms: list[str] = Field(
        default_factory=list,
        description="Symptoms or clinical findings explicitly reported in the note.",
    )
    medications: list[Medication] = Field(
        default_factory=list,
        description="Medications explicitly mentioned with dose (or null) and status.",
    )
    allergies_or_warnings: list[str] = Field(
        default_factory=list,
        description="Allergies, adverse reactions, intolerances, or clinical warnings.",
    )
    follow_up_actions: list[str] = Field(
        default_factory=list,
        description="Follow-up instructions, recommendations, appointments, or verifications.",
    )
    uncertainty_flags: list[str] = Field(
        default_factory=list,
        description="Anything missing, ambiguous, unconfirmed, illegible, or needing doctor verification.",
    )


class ExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note_id: str
    extraction: ClinicalNoteExtraction
    model: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    attempts: int
    used_fallback: bool = False

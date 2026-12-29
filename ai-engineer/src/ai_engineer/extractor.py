"""German clinical note extractor using OpenAI Structured Outputs + retry/fallback."""

import time
from typing import Any

from openai import OpenAI
from pydantic import ValidationError

from .config import Settings, estimate_cost_usd
from .schema import ClinicalNoteExtraction, ClinicalNoteInput, ExtractionResult, Medication

SYSTEM_PROMPT = """You are a careful clinical information extraction assistant.
Extract structured JSON from a single German clinical note following the exact schema.

Strict rules:
1. Extract ONLY facts explicitly present in the note. Never invent, alter, or guess doses, dates, diagnoses, or medications. Preserve German prefixes and negations verbatim (e.g., keep "unkomplizierte Zystitis", NEVER drop "un-" to produce "komplizierte Zystitis").
2. For `medications`:
   - `name`: medication name as written (if truncated/illegible, keep the visible text such as "Metf...").
   - `dose`: dose string only when clearly confirmed (e.g. "400mg", "5mg", "3g"). If a dose is missing, illegible, tentative, or contains "?" (e.g. "1000?"), MUST be `null` (never include "?" in `dose`) and note the uncertainty in `uncertainty_flags`.
   - `status`:
     - "active": currently/regularly taken (e.g. "regelmaessig eingenommen", "b. Bed.")
     - "stopped": discontinued or stopped (e.g. "abgesetzt")
     - "prescribed": newly prescribed (e.g. "Rezept")
     - "uncertain": merely discussed/proposed, illegible, truncated, or unclear
3. For `symptoms`: list symptoms or relevant clinical findings explicitly noted (do not list normal findings like "kein Fieber" or "o.B." as symptoms).
4. For `allergies_or_warnings`: include suspected/confirmed allergies, adverse drug reactions (including side effects that caused a medication to be stopped, e.g. "Knochelodem" under Amlodipin), intolerances, and safety warnings (e.g. holding medication before contrast CT / KM-CT).
5. For `follow_up_actions`: include recommendations, return precautions, scheduled appointments, and required verifications.
6. For `uncertainty_flags`: explicitly flag anything missing, incomplete, unconfirmed, illegible, truncated, or requiring doctor/practice verification (e.g. missing discharge letter, unconfirmed allergy, unclear medication/dose/date).
7. Keep extracted phrases concise and faithful to the German source note.
"""


def _mock_extract(note: ClinicalNoteInput) -> ClinicalNoteExtraction:
    """Deterministic offline mock for testing the pipeline and evaluation checks."""
    presets: dict[str, ClinicalNoteExtraction] = {
        "note_01": ClinicalNoteExtraction(
            symptoms=["trockener Reizhusten seit 3 Tagen"],
            medications=[Medication(name="Ibuprofen", dose="400mg", status="active")],
            allergies_or_warnings=[],
            follow_up_actions=[
                "viel trinken",
                "Wiedervorstellung bei Fieber > 38.5 C",
            ],
            uncertainty_flags=[],
        ),
        "note_02": ClinicalNoteExtraction(
            symptoms=["Hypertonie-Kontrolle", "RR 148/92 mmHg (links)", "Knochelodem"],
            medications=[
                Medication(name="Ramipril", dose="5mg", status="active"),
                Medication(name="Amlodipin", dose="5mg", status="stopped"),
                Medication(name="HCT", dose="12.5mg", status="uncertain"),
            ],
            allergies_or_warnings=["Knochelodem unter Amlodipin"],
            follow_up_actions=[
                "Umstellung auf Ramipril 5mg + HCT 12.5mg besprochen",
            ],
            uncertainty_flags=[
                "Umstellung auf Ramipril 5mg + HCT 12.5mg nur besprochen, Rezeptstatus unklar",
            ],
        ),
        "note_03": ClinicalNoteExtraction(
            symptoms=["Z.n. Sturz letzte Woche (KH-Aufenthalt)"],
            medications=[],
            allergies_or_warnings=[],
            follow_up_actions=[
                "Termin zur Nachsorge am kommenden Dienstag",
                "KH-Entlassbrief anfordern/pruefen",
            ],
            uncertainty_flags=[
                "KH-Brief liegt noch nicht vor",
                "Auskunft nur telefonisch durch Angehoerige",
                "Keine neuen Medikamente bekannt (unbestaetigt)",
                "Genaues Datum fuer 'kommenden Dienstag' fehlt",
            ],
        ),
        "note_04": ClinicalNoteExtraction(
            symptoms=["unkomplizierte Zystitis", "Nitrit positiv"],
            medications=[Medication(name="Fosfomycin", dose="3g", status="prescribed")],
            allergies_or_warnings=["V.a. Penicillinallergie (Exanthem 2018)"],
            follow_up_actions=["Kontrolle nur bei Persistenz"],
            uncertainty_flags=["Penicillinallergie (Exanthem 2018) nicht gesichert"],
        ),
        "note_05": ClinicalNoteExtraction(
            symptoms=[],
            medications=[Medication(name="Metf...", dose=None, status="uncertain")],
            allergies_or_warnings=["Pause vor KM-CT (Kontrastmittel-CT)"],
            follow_up_actions=[
                "Dosierung und genauer Termin mit der Praxis verifizieren",
            ],
            uncertainty_flags=[
                "Unleserliche/unvollstaendige Notiz: Medikamentenname 'Metf...' unklar",
                "Dosierung '1000?' unsicher — auf null gesetzt",
                "Genauer Termin '14.05.' muss mit der Praxis verifiziert werden",
            ],
        ),
    }
    if note.id in presets:
        return presets[note.id]
    return ClinicalNoteExtraction(
        uncertainty_flags=[f"No mock preset defined for {note.id}; manual review required."]
    )


def _fallback_extraction(note_id: str, reason: str) -> ClinicalNoteExtraction:
    """Safe fallback when structured extraction fails after retries."""
    return ClinicalNoteExtraction(
        uncertainty_flags=[
            f"Automatic extraction failed for {note_id}: {reason}. Manual doctor review required."
        ]
    )


def extract_note(
    note: ClinicalNoteInput,
    client: OpenAI | None = None,
    settings: Settings | None = None,
    mock: bool = False,
) -> ExtractionResult:
    """Extract a strict ClinicalNoteExtraction for a single note with retry/fallback."""
    cfg = settings or Settings()
    start = time.perf_counter()

    if mock:
        extraction = _mock_extract(note)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return ExtractionResult(
            note_id=note.id,
            extraction=extraction,
            model="mock",
            latency_ms=latency_ms,
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
            attempts=1,
            used_fallback=False,
        )

    if client is None:
        if not cfg.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Set it in .env or pass --mock to run offline."
            )
        client = OpenAI(api_key=cfg.openai_api_key)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Note ID: {note.id}\nLanguage: {note.language}\nText:\n{note.text}",
        },
    ]

    total_input_tokens = 0
    total_output_tokens = 0
    last_error = "unknown error"
    max_attempts = cfg.max_retries + 1

    for attempt in range(1, max_attempts + 1):
        try:
            response = client.chat.completions.parse(
                model=cfg.openai_model,
                messages=messages,
                response_format=ClinicalNoteExtraction,
                temperature=0.0,
            )

            if response.usage:
                total_input_tokens += response.usage.prompt_tokens
                total_output_tokens += response.usage.completion_tokens

            message = response.choices[0].message
            if message.refusal:
                raise ValueError(f"Model refusal: {message.refusal}")
            if message.parsed is None:
                raise ValueError("Model returned empty parsed payload.")

            # Double-check strict Pydantic validation (forbids extra fields, checks literals).
            validated = ClinicalNoteExtraction.model_validate(message.parsed.model_dump())
            latency_ms = round((time.perf_counter() - start) * 1000, 2)

            return ExtractionResult(
                note_id=note.id,
                extraction=validated,
                model=cfg.openai_model,
                latency_ms=latency_ms,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                estimated_cost_usd=estimate_cost_usd(
                    cfg.openai_model, total_input_tokens, total_output_tokens
                ),
                attempts=attempt,
                used_fallback=False,
            )
        except ValidationError as exc:
            last_error = f"ValidationError: {exc}"
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous output failed strict schema validation:\n{exc}\n"
                        "Please return valid JSON matching the schema without inventing data."
                    ),
                }
            )
        except Exception as exc:  # API/network/parse errors
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_attempts:
                time.sleep(0.5 * attempt)

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return ExtractionResult(
        note_id=note.id,
        extraction=_fallback_extraction(note.id, last_error),
        model=cfg.openai_model,
        latency_ms=latency_ms,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        estimated_cost_usd=estimate_cost_usd(
            cfg.openai_model, total_input_tokens, total_output_tokens
        ),
        attempts=max_attempts,
        used_fallback=True,
    )

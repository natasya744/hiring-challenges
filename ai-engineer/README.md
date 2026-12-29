# AI Engineer — Practical Exercise (ClinicOS / NoscAi)

- **Timebox:** 60–90 minutes (please stop at 90 minutes — we value judgment over polish)
- **AI Policy:** You may use any AI coding tools you normally use (Claude Code, Cursor, Copilot, etc.). In our follow-up call, we will walk through your code line by line and make a small live change together.
- **Data Notice:** All notes in `data/clinical_notes.json` are 100% synthetic.

## Task

Build a small Python script or service that takes the 5 synthetic German clinical notes in [`data/clinical_notes.json`](./data/clinical_notes.json) and extracts a strict JSON structure per note:

- `symptoms`: `string[]`
- `medications`: `Array<{ name: string, dose: string | null, status: "active" | "stopped" | "prescribed" | "uncertain" }>`
- `allergies_or_warnings`: `string[]`
- `follow_up_actions`: `string[]`
- `uncertainty_flags`: `string[]` (anything missing, ambiguous, or requiring doctor verification)

## Requirements

1. Enforce a strict schema (e.g., Pydantic) with validation and retry/fallback handling.
2. Never hallucinate doses, dates, or diagnoses — uncertain or incomplete information (such as `note_03`, `note_04`, `note_05`) must surface in `uncertainty_flags` with `null` / `"uncertain"` values.
3. Add a lightweight evaluation script (at least 5 automated checks covering schema validity, no fabricated values, and medication status accuracy) and log latency + estimated token cost per note.
4. Keep everything runnable locally (README with a 2-command setup; you may use any LLM API or a clean mock/local model interface with real prompt + evaluation logic).

## Quickstart (2-command setup)

Run from `hiring-challenges/ai-engineer` (copy `.env.example` to `.env` and add your `OPENAI_API_KEY` for live OpenAI calls, or pass `--mock` to run offline without a key):

```bash
uv sync
uv run ai-engineer && uv run ai-engineer-eval
```

Offline / no-key mode:

```bash
uv run ai-engineer --mock && uv run ai-engineer-eval
```

Run validation checks only (re-checks the saved `outputs/extractions.json` across 8 automated checks: schema validity, note coverage, no fabricated doses, uncertainty flags, medication status accuracy, allergy warnings, clinical qualifier accuracy, and adverse reaction capture):

```bash
uv run ai-engineer-eval
```

### Decision Log

1. **Structured extraction:** Used Pydantic models with OpenAI Structured Outputs to enforce a consistent, validated extraction schema.
2. **Clinical accuracy:** Prioritized faithful extraction over inference, preserving negations, clinical qualifiers, and uncertainty instead of inventing missing information.
3. **Medication handling:** Used explicit medication status values (`active`, `stopped`, `prescribed`, `uncertain`) to distinguish medication states.
4. **Reliability:** Implemented retry handling and a fallback extraction path to prevent failures from silently producing fabricated clinical data.
5. **Evaluation:** Added a mock mode and automated evaluation checks to validate schema compliance, note coverage, medication status, uncertainty handling, and potential hallucinations.

## Deliverables (within 72 hours)

1. Link to a Git repository (public or private invite, no proprietary code).
2. A **5-to-6-line Decision Log** in `README.md`: what you built first, the biggest tradeoff you made, where AI tools helped or fell short, and what you would improve with another day.
3. A **3-to-5-minute Loom video** (screen + voice): demo your run + eval output and walk us through your design choices.

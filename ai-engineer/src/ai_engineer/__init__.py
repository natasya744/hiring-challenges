"""CLI entry point for extracting structured JSON from synthetic German clinical notes."""

import argparse
import json
from pathlib import Path

from openai import OpenAI

from .config import Settings
from .extractor import extract_note
from .schema import ClinicalNoteInput, ExtractionResult


def load_notes(path: Path) -> list[ClinicalNoteInput]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [ClinicalNoteInput.model_validate(item) for item in raw]


def run_batch(
    input_path: Path,
    output_path: Path,
    model: str | None = None,
    mock: bool = False,
) -> list[ExtractionResult]:
    settings = Settings()
    if model:
        settings.openai_model = model

    notes = load_notes(input_path)
    client: OpenAI | None = None
    if not mock:
        if not settings.openai_api_key:
            raise SystemExit(
                "OPENAI_API_KEY not found in .env. Add it or pass --mock to run offline."
            )
        client = OpenAI(api_key=settings.openai_api_key)

    results: list[ExtractionResult] = []
    for note in notes:
        result = extract_note(note, client=client, settings=settings, mock=mock)
        results.append(result)
        status = "FALLBACK" if result.used_fallback else "OK"
        print(
            f"[{status}] {result.note_id} | model={result.model} | "
            f"attempts={result.attempts} | latency={result.latency_ms:.1f}ms | "
            f"tokens={result.input_tokens}/{result.output_tokens} | "
            f"est_cost=${result.estimated_cost_usd:.6f}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "id": r.note_id,
            "extraction": r.extraction.model_dump(),
            "meta": {
                "model": r.model,
                "latency_ms": r.latency_ms,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "estimated_cost_usd": r.estimated_cost_usd,
                "attempts": r.attempts,
                "used_fallback": r.used_fallback,
            },
        }
        for r in results
    ]
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    total_latency = sum(r.latency_ms for r in results)
    total_cost = sum(r.estimated_cost_usd for r in results)
    print(
        f"\nSaved {len(results)} extractions to {output_path} "
        f"(total_latency={total_latency:.1f}ms, total_est_cost=${total_cost:.6f})"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract strict JSON from synthetic German clinical notes."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/clinical_notes.json"),
        help="Path to input clinical notes JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/extractions.json"),
        help="Path to write extracted JSON output.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override OpenAI model (defaults to OPENAI_MODEL or gpt-4o-mini).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic offline mock extractor instead of calling OpenAI.",
    )
    args = parser.parse_args()
    run_batch(args.input, args.output, model=args.model, mock=args.mock)


if __name__ == "__main__":
    main()

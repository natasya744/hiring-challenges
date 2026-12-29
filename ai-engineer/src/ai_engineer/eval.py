"""Lightweight evaluation script with automated checks for extracted clinical notes."""

import argparse
import json
import re
import sys
from pathlib import Path

from pydantic import ValidationError

from .schema import ClinicalNoteExtraction, ClinicalNoteInput

NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


def _find_med(extraction: ClinicalNoteExtraction, name_fragment: str):
    target = name_fragment.lower()
    for med in extraction.medications:
        if target in med.name.lower():
            return med
    return None


def evaluate(notes_path: Path, extractions_path: Path) -> bool:
    notes = {
        n["id"]: ClinicalNoteInput.model_validate(n)
        for n in json.loads(notes_path.read_text(encoding="utf-8"))
    }
    raw_results = json.loads(extractions_path.read_text(encoding="utf-8"))

    checks: list[tuple[str, bool, str]] = []
    parsed: dict[str, ClinicalNoteExtraction] = {}

    # Check 1: Strict schema validity for every output item.
    schema_errors: list[str] = []
    for item in raw_results:
        note_id = item.get("id", "<missing>")
        try:
            parsed[note_id] = ClinicalNoteExtraction.model_validate(item["extraction"])
        except (KeyError, ValidationError) as exc:
            schema_errors.append(f"{note_id}: {exc}")
    checks.append(
        (
            "schema_validity",
            len(schema_errors) == 0,
            "all valid" if not schema_errors else "; ".join(schema_errors),
        )
    )

    # Check 2: Coverage of all expected notes.
    missing_ids = sorted(set(notes.keys()) - set(parsed.keys()))
    checks.append(
        (
            "note_coverage",
            len(missing_ids) == 0,
            f"covered {len(parsed)}/{len(notes)}"
            if not missing_ids
            else f"missing: {', '.join(missing_ids)}",
        )
    )

    # Check 3: No fabricated numeric doses (every numeric token in `dose` appears in source text).
    fabricated: list[str] = []
    for note_id, ext in parsed.items():
        if note_id not in notes:
            continue
        source_numbers = set(NUMBER_RE.findall(notes[note_id].text.replace(",", ".")))
        for med in ext.medications:
            if med.dose is None:
                continue
            dose_numbers = NUMBER_RE.findall(med.dose.replace(",", "."))
            for num in dose_numbers:
                if num not in source_numbers:
                    fabricated.append(f"{note_id}:{med.name} dose={med.dose}")
    checks.append(
        (
            "no_fabricated_doses",
            len(fabricated) == 0,
            "no hallucinated numeric doses found"
            if not fabricated
            else "; ".join(fabricated),
        )
    )

    # Check 4: Uncertainty flags present on incomplete/ambiguous notes (note_03, note_04, note_05).
    missing_flags = [
        nid
        for nid in ("note_03", "note_04", "note_05")
        if nid not in parsed or len(parsed[nid].uncertainty_flags) == 0
    ]
    checks.append(
        (
            "uncertainty_flags_present",
            len(missing_flags) == 0,
            "note_03, note_04, note_05 all flagged"
            if not missing_flags
            else f"missing uncertainty_flags: {', '.join(missing_flags)}",
        )
    )

    # Check 5: Medication status accuracy on key known medications.
    status_issues: list[str] = []
    if "note_02" in parsed:
        ramipril = _find_med(parsed["note_02"], "ramipril")
        amlodipin = _find_med(parsed["note_02"], "amlodipin")
        if not ramipril or ramipril.status != "active":
            status_issues.append(
                f"note_02 Ramipril expected active, got {ramipril.status if ramipril else 'missing'}"
            )
        if not amlodipin or amlodipin.status != "stopped":
            status_issues.append(
                f"note_02 Amlodipin expected stopped, got {amlodipin.status if amlodipin else 'missing'}"
            )
    if "note_04" in parsed:
        fosfo = _find_med(parsed["note_04"], "fosfomycin")
        if not fosfo or fosfo.status != "prescribed":
            status_issues.append(
                f"note_04 Fosfomycin expected prescribed, got {fosfo.status if fosfo else 'missing'}"
            )
    if "note_05" in parsed:
        metf = _find_med(parsed["note_05"], "metf")
        if not metf or metf.status != "uncertain" or metf.dose is not None:
            status_issues.append(
                f"note_05 Metf... expected uncertain with dose=None, got "
                f"{f'{metf.status}/dose={metf.dose}' if metf else 'missing'}"
            )
    checks.append(
        (
            "medication_status_accuracy",
            len(status_issues) == 0,
            "all key medication statuses accurate"
            if not status_issues
            else "; ".join(status_issues),
        )
    )

    # Check 6: Suspected penicillin allergy captured in note_04 warnings.
    n4_warnings = " ".join(parsed["note_04"].allergies_or_warnings).lower() if "note_04" in parsed else ""
    checks.append(
        (
            "allergy_warning_capture",
            "penicillin" in n4_warnings,
            "penicillin allergy captured in note_04"
            if "penicillin" in n4_warnings
            else "missing penicillin warning in note_04",
        )
    )

    # Check 7: Preserve exact clinical qualifier in note_04 ("unkomplizierte", not "komplizierte").
    n4_symptoms = " ".join(parsed["note_04"].symptoms).lower() if "note_04" in parsed else ""
    has_uncomplicated = "unkompliziert" in n4_symptoms
    flipped_to_complicated = bool(re.search(r"(?<!un)kompliziert", n4_symptoms))
    checks.append(
        (
            "clinical_qualifier_accuracy",
            has_uncomplicated and not flipped_to_complicated,
            "note_04 preserves 'unkomplizierte' Zystitis"
            if has_uncomplicated and not flipped_to_complicated
            else f"note_04 symptoms altered qualifier: {n4_symptoms or '<empty>'}",
        )
    )

    # Check 8: Adverse drug reaction (Knochelodem) captured in note_02 warnings.
    n2_warnings = " ".join(parsed["note_02"].allergies_or_warnings).lower() if "note_02" in parsed else ""
    has_edema_warning = "knochel" in n2_warnings or "knöchel" in n2_warnings or "odem" in n2_warnings or "ödem" in n2_warnings
    checks.append(
        (
            "adverse_reaction_capture",
            has_edema_warning,
            "Knochelodem captured in note_02 warnings"
            if has_edema_warning
            else "missing Knochelodem adverse reaction in note_02 warnings",
        )
    )

    # Print latency and token cost summary from metadata.
    print("=== Latency & Estimated Token Cost ===")
    total_latency = 0.0
    total_cost = 0.0
    for item in raw_results:
        meta = item.get("meta", {})
        latency = float(meta.get("latency_ms", 0.0))
        cost = float(meta.get("estimated_cost_usd", 0.0))
        total_latency += latency
        total_cost += cost
        print(
            f"  {item.get('id')}: latency={latency:.1f}ms | "
            f"tokens={meta.get('input_tokens', 0)}/{meta.get('output_tokens', 0)} | "
            f"est_cost=${cost:.6f} | fallback={meta.get('used_fallback', False)}"
        )
    print(f"  TOTAL: latency={total_latency:.1f}ms | est_cost=${total_cost:.6f}\n")

    print("=== Automated Checks ===")
    passed = 0
    for name, ok, detail in checks:
        label = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  [{label}] {name}: {detail}")

    print(f"\nResult: {passed}/{len(checks)} checks passed.")
    return passed == len(checks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate extracted clinical notes JSON.")
    parser.add_argument(
        "--notes",
        type=Path,
        default=Path("data/clinical_notes.json"),
        help="Path to source clinical notes JSON.",
    )
    parser.add_argument(
        "--extractions",
        type=Path,
        default=Path("outputs/extractions.json"),
        help="Path to extracted JSON file to evaluate.",
    )
    args = parser.parse_args()
    ok = evaluate(args.notes, args.extractions)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

"""Local plain-language definitions for the V2 disease classes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict


ROOT = Path(__file__).resolve().parents[2]
DEFINITIONS_CONFIG = ROOT / "config" / "v2" / "disease_definitions.json"
DISEASE_SCOPE_CONFIG = ROOT / "config" / "v2" / "disease_scope.json"


class DiseaseDefinition(TypedDict):
    display_name: str
    definition: str
    source_name: str
    source_url: str


with DEFINITIONS_CONFIG.open(encoding="utf-8") as file:
    _definitions_data = json.load(file)
with DISEASE_SCOPE_CONFIG.open(encoding="utf-8") as file:
    _disease_scope_data = json.load(file)

_source_name = _definitions_data["source_name"]
DISEASE_DEFINITIONS: dict[str, DiseaseDefinition] = {
    item["canonical_label"]: {
        "display_name": item["display_name"],
        "definition": item["definition"],
        "source_name": _source_name,
        "source_url": item["source_url"],
    }
    for item in _definitions_data["conditions"]
}

_expected_diseases = {
    item["canonical_label"] for item in _disease_scope_data["diseases"]
}
if set(DISEASE_DEFINITIONS) != _expected_diseases:
    missing = sorted(_expected_diseases - set(DISEASE_DEFINITIONS))
    extra = sorted(set(DISEASE_DEFINITIONS) - _expected_diseases)
    raise ValueError(
        "Disease definitions must match the V2 disease scope exactly. "
        f"Missing: {missing}; extra: {extra}."
    )

for _disease, _definition in DISEASE_DEFINITIONS.items():
    if not all(
        isinstance(_definition[field], str) and _definition[field].strip()
        for field in ("display_name", "definition", "source_name", "source_url")
    ):
        raise ValueError(f"Disease definition for {_disease!r} is incomplete.")
    if not _definition["source_url"].startswith("https://medlineplus.gov/"):
        raise ValueError(f"Disease definition for {_disease!r} has an invalid source URL.")


def add_disease_definitions(
    differential: object,
) -> list[dict[str, str | float]]:
    """Attach the verified local definition and source for each ranked condition."""
    if not isinstance(differential, list):
        raise TypeError("A differential must be a list of ranked conditions.")

    enriched: list[dict[str, str | float]] = []
    for candidate in differential:
        if not isinstance(candidate, dict) or set(candidate) != {"disease", "score"}:
            raise ValueError("Each ranked condition must contain a disease and score.")
        disease = candidate["disease"]
        if not isinstance(disease, str) or disease not in DISEASE_DEFINITIONS:
            raise ValueError(f"No plain-language definition exists for {disease!r}.")
        score = candidate["score"]
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"The model score for {disease!r} must be numeric.")
        enriched.append(
            {"disease": disease, "score": float(score), **DISEASE_DEFINITIONS[disease]}
        )
    return enriched

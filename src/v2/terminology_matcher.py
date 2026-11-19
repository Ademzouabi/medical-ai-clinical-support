"""Extract V2 feature states from symptom text.

This module only recognizes symptom language. It does not diagnose, rank
diseases, ask follow-up questions, or infer that an unmentioned symptom is
absent. A returned value is 1 (clear presence), 0 (clear explicit absence),
or None (unknown, including no mention or conflicting evidence).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional


ROOT = Path(__file__).resolve().parents[2]
FEATURE_SCHEMA_PATH = ROOT / "config" / "v2" / "feature_schema.json"
TERMINOLOGY_PATH = ROOT / "data" / "terminology" / "terminology_v2.json"


def _load_configuration() -> tuple[list[str], dict[str, list[str]]]:
    """Load vocabulary and fail early if it does not exactly cover V2 schema."""
    schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    vocabulary = json.loads(TERMINOLOGY_PATH.read_text(encoding="utf-8"))
    feature_names = [item["name"] for item in schema["features"]]
    entries = vocabulary["features"]
    by_name = {entry["feature"]: entry for entry in entries}

    if len(by_name) != len(entries):
        raise ValueError("V2 terminology contains duplicate feature entries.")
    if set(by_name) != set(feature_names):
        missing = sorted(set(feature_names) - set(by_name))
        extra = sorted(set(by_name) - set(feature_names))
        raise ValueError(f"V2 terminology/schema mismatch; missing={missing}, extra={extra}")

    terms: dict[str, list[str]] = {}
    alias_owner: dict[str, str] = {}
    for name in feature_names:
        entry = by_name[name]
        phrases = [entry["preferred_term"], *entry.get("synonyms", [])]
        normalized = []
        for phrase in phrases:
            key = _normalize(phrase)
            if not key:
                raise ValueError(f"Empty terminology phrase for {name!r}.")
            previous = alias_owner.get(key)
            if previous is not None and previous != name:
                raise ValueError(f"Ambiguous phrase {phrase!r} maps to both {previous!r} and {name!r}.")
            alias_owner[key] = name
            normalized.append(key)
        terms[name] = sorted(set(normalized), key=lambda value: (-len(value), value))
    return feature_names, terms


def _normalize(text: str) -> str:
    """Normalize punctuation and common contractions while preserving words."""
    text = text.lower().replace("’", "'")
    # Preserve sentence boundaries so negation cannot spill into the next one.
    text = re.sub(r"[.!?;\n]+", lambda match: " questionmark boundarymarker " if "?" in match.group() else " boundarymarker ", text)
    text = re.sub(r"\bcan't\b", "cannot", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\b(don't|doesn't|didn't|isn't|aren't|wasn't|weren't)\b", "not", text)
    text = re.sub(r"\b(haven't|hasn't|hadn't)\b", "not", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


FEATURES, FEATURE_TERMS = _load_configuration()
_ALL_TERMS = sorted(
    (
        (re.compile(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"), feature, len(term))
        for feature, terms in FEATURE_TERMS.items()
        for term in terms
    ),
    key=lambda item: (-item[2], item[0].pattern),
)

# These boundaries separate independent claims. Commas are intentionally not
# boundaries so a phrase such as "no fever, cough, or chills" stays in scope.
_CLAUSE_SPLIT = re.compile(r"\b(?:but|however|although|whereas|except|boundarymarker)\b")
_NEGATION = re.compile(
    r"\b(?:no longer|not anymore|no|not|never|without|deny|denies|denied|negative for|absence of)\b"
)
_UNCERTAINTY = re.compile(
    r"\b(?:maybe|perhaps|possibly|probably|might|may|could|suspect|unsure|uncertain|"
    r"not sure|not think|not know if|think i have|think i may have|think i might have|"
    r"if i have|whether|rule out)\b"
)
_QUESTION = re.compile(
    r"\b(?:do i have|do you have|have you had|could i have|might i have|"
    r"am i experiencing|is this|any chance of|wonder if i have)\b"
)
_OTHER_PERSON = re.compile(
    r"\b(?:my|the)\s+(?:mother|mom|father|dad|parent|wife|husband|"
    r"brother|sister|child|son|daughter|friend|patient|someone else)\b"
)
_HISTORICAL = re.compile(
    r"\b(?:used to|previously|formerly|had|yesterday|last (?:night|week|month|year)|"
    r"earlier this (?:week|month|year)|in the past)\b"
)
_RESOLVED = re.compile(r"\b(?:gone|resolved|stopped|ended|went away|cleared up)\b")
_RESOLVED_NEGATED = re.compile(
    r"\b(?:not|never|no)\s+(?:yet\s+)?(?:gone|resolved|stopped|ended|went away|cleared up)\b"
)
_NON_PATIENT_CONTEXT = re.compile(
    r"^(?:the article|this article|the website|the textbook|symptoms? of|signs? of|"
    r"what causes|common symptoms? include|common signs? include)\b|"
    r"\b(?:are|is) common symptoms? of\b|\b(?:can|may|might) cause\b"
)


def _find_mentions(clause: str) -> list[tuple[int, int, str]]:
    """Find non-overlapping longest vocabulary phrases using word boundaries."""
    candidates: list[tuple[int, int, str]] = []
    for pattern, feature, _ in _ALL_TERMS:
        candidates.extend((match.start(), match.end(), feature) for match in pattern.finditer(clause))
    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))

    selected: list[tuple[int, int, str]] = []
    occupied_until = -1
    for start, end, feature in candidates:
        if start >= occupied_until:
            selected.append((start, end, feature))
            occupied_until = end
    return selected


def _state_for_mention(clause: str, start: int, end: int) -> Optional[int]:
    """Classify one phrase using local negation, uncertainty, and question cues."""
    # Keep cues local to this symptom to reduce accidental scope across a long
    # sentence. A clause-level negation still covers coordinated symptom lists.
    prefix = clause[max(0, start - 90):start]
    suffix = clause[end:min(len(clause), end + 30)]
    words_before = prefix.split()
    local_prefix = " ".join(words_before[-9:])
    words_after = suffix.split()

    if (
        _UNCERTAINTY.search(local_prefix)
        or _QUESTION.search(local_prefix)
        or "questionmark" in clause
    ):
        return None

    nearby_after = " ".join(words_after[:7])
    if _RESOLVED_NEGATED.search(nearby_after):
        return 1
    if _RESOLVED.search(nearby_after):
        return 0

    # A clear positive cue after a negative cue starts a new assertion scope.
    last_negation = None
    for match in _NEGATION.finditer(prefix):
        last_negation = match
    positive_reset = list(
        re.finditer(
            r"\b(?:but|however|yes|then|later|now|just|i have|i has|report|reports|reported|"
            r"experience|experiences|experienced|experiencing)\b",
            prefix,
        )
    )
    if last_negation and (not positive_reset or positive_reset[-1].start() < last_negation.start()):
        return 0

    # Past mentions without a clear current-state statement remain unknown.
    if _HISTORICAL.search(local_prefix) or _HISTORICAL.search(" ".join(words_after[:7])):
        return None

    return 1


def extract_feature_states(text: str) -> dict[str, Optional[int]]:
    """Return all 47 V2 features in schema order as 1, 0, or None.

    Unmentioned symptoms remain None. If the text contains both clear positive
    and negative evidence for the same feature, that feature also remains None.
    Statements explicitly attributed to another person are ignored.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    normalized = _normalize(text)
    evidence: dict[str, set[int]] = {feature: set() for feature in FEATURES}
    for clause in _CLAUSE_SPLIT.split(normalized):
        if (
            not clause.strip()
            or _OTHER_PERSON.search(clause)
            or _NON_PATIENT_CONTEXT.search(clause.strip())
        ):
            continue
        for start, end, feature in _find_mentions(clause):
            state = _state_for_mention(clause, start, end)
            if state is not None:
                evidence[feature].add(state)

    return {
        feature: next(iter(states)) if len(states) == 1 else None
        for feature, states in evidence.items()
    }


def match_features(text: str) -> dict[str, Optional[int]]:
    """Compatibility-friendly public name for feature-state extraction."""
    return extract_feature_states(text)


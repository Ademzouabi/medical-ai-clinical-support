"""Select a small number of V2 symptom follow-up questions for the app.

Questions are selected from the training-only disease-feature map. The rule is
experimental and dataset-based; it is not clinical guidance. It considers the
model's current top three diseases, permits features ranked in the map's top
ten for at least one of those candidates, then chooses the eligible feature
with the greatest estimated information gain. Model scores are not calibrated
clinical probabilities, so the gain is only a ranking heuristic.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .partial_input_logistic_predictor import (
    FEATURES,
    RAW_TO_CANONICAL_LABEL,
    predict_partial,
    validate_feature_states,
)


ROOT = Path(__file__).resolve().parents[2]
FEATURE_CONFIG = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_MAP = ROOT / "reports" / "v2" / "disease_feature_map.json"
TERMINOLOGY = ROOT / "data" / "terminology" / "terminology_v2.json"

TOP_CANDIDATE_COUNT = 3
MAP_ASSOCIATION_TOP_N = 10
MAX_FOLLOW_UP_QUESTIONS = 3


# These plain-language terms are used only for question display. They do not
# change the approved model feature names or the input schema.
QUESTION_TERMS = {
    "dyspnea": "shortness of breath",
    "peripheral_edema": "swelling in your legs or ankles",
    "dysphagia": "difficulty swallowing",
    "syncope": "fainting",
    "dysuria": "painful urination",
    "pruritus": "itchy skin",
    "myalgia": "muscle pain",
    "apnea": "pauses in breathing during sleep",
    "paresthesia": "pins and needles",
}


def _load_feature_terms() -> dict[str, str]:
    config = json.loads(TERMINOLOGY.read_text(encoding="utf-8"))
    terms = {
        item["feature"]: item["preferred_term"]
        for item in config.get("features", [])
    }
    if set(terms) != set(FEATURES):
        raise ValueError("V2 question terminology must cover the exact feature schema.")
    return terms


def _load_association_map() -> tuple[dict[str, dict[str, float]], dict[str, dict[str, int]]]:
    document = json.loads(DISEASE_MAP.read_text(encoding="utf-8"))
    if document.get("source_partition") != "data/processed/v2/train.csv":
        raise ValueError("Question selection requires a disease map built from train.csv.")
    if document.get("feature_order") != FEATURES:
        raise ValueError("Disease-feature map feature order differs from V2 schema.")

    expected_diseases = set(RAW_TO_CANONICAL_LABEL.values())
    disease_records = document.get("diseases")
    if not isinstance(disease_records, dict) or set(disease_records) != expected_diseases:
        raise ValueError("Disease-feature map must contain all 36 V2 diseases.")

    probabilities: dict[str, dict[str, float]] = {}
    ranks: dict[str, dict[str, int]] = {}
    for disease, records in disease_records.items():
        if not isinstance(records, list) or len(records) != len(FEATURES):
            raise ValueError(f"Map for {disease!r} must contain all 47 features.")
        disease_probabilities: dict[str, float] = {}
        disease_ranks: dict[str, int] = {}
        # The JSON list is already sorted by association strength; unlike the
        # companion CSV, individual JSON records do not store a rank field.
        for rank, record in enumerate(records, start=1):
            feature = record.get("feature")
            probability = record.get("p_feature_given_disease")
            if feature not in FEATURES or feature in disease_probabilities:
                raise ValueError(f"Invalid or repeated feature in map for {disease!r}.")
            if type(rank) is not int or not 1 <= rank <= len(FEATURES):
                raise ValueError(f"Invalid association rank for {disease!r}/{feature!r}.")
            if (
                isinstance(probability, bool)
                or not isinstance(probability, (int, float))
                or not math.isfinite(probability)
                or not 0 < probability < 1
            ):
                raise ValueError(f"Invalid feature probability for {disease!r}/{feature!r}.")
            disease_probabilities[feature] = float(probability)
            disease_ranks[feature] = rank
        if set(disease_probabilities) != set(FEATURES) or set(disease_ranks.values()) != set(
            range(1, len(FEATURES) + 1)
        ):
            raise ValueError(f"Map for {disease!r} has incomplete feature ranks.")
        probabilities[disease] = disease_probabilities
        ranks[disease] = disease_ranks
    return probabilities, ranks


FEATURE_TERMS = _load_feature_terms()
FEATURE_PROBABILITIES, ASSOCIATION_RANKS = _load_association_map()
CANONICAL_DISEASES = set(RAW_TO_CANONICAL_LABEL.values())


def _question_text(feature: str) -> str:
    term = QUESTION_TERMS.get(feature, FEATURE_TERMS[feature])
    return f"Are you currently experiencing {term}?"


def _binary_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Calculate entropy safely for probabilities that may be near 0 or 1."""
    clipped = np.clip(probabilities, 1e-15, 1.0 - 1e-15)
    return -(clipped * np.log(clipped) + (1.0 - clipped) * np.log1p(-clipped))


def select_next_question(
    feature_states: dict[str, Optional[int]],
    asked_features: Sequence[str] = (),
) -> dict[str, object]:
    """Select one candidate-mapped follow-up question or explain why to stop.

    A symptom that has already been asked is excluded even if the user answered
    "unsure" and its state therefore remains ``None``. A confirmed no is stored
    as 0; uncertainty is never converted to no.

    Returns a dictionary with ``question`` set to either a question record or
    ``None``, a ``stop_reason``, and the current top-three disease candidates.
The V2 API calls this selector to build the application's follow-up flow.
    """
    validate_feature_states(feature_states)
    if isinstance(asked_features, (str, bytes)):
        raise TypeError("asked_features must be a sequence of feature names.")
    if not isinstance(asked_features, Sequence):
        raise TypeError("asked_features must be a sequence of feature names.")
    if any(not isinstance(feature, str) for feature in asked_features):
        raise TypeError("Every asked feature name must be a string.")
    if len(set(asked_features)) != len(asked_features):
        raise ValueError("asked_features cannot contain duplicates.")
    unknown_asked = sorted(set(asked_features) - set(FEATURES))
    if unknown_asked:
        raise ValueError(f"asked_features contains unknown names: {unknown_asked}.")

    full_ranking = predict_partial(feature_states, top_k=len(CANONICAL_DISEASES))
    if len(full_ranking) != len(CANONICAL_DISEASES):
        raise ValueError("Partial predictor must return all 36 disease candidates.")
    candidate_names = [item["disease"] for item in full_ranking]
    scores = np.asarray([item["score"] for item in full_ranking], dtype=float)
    if (
        len(set(candidate_names)) != len(CANONICAL_DISEASES)
        or set(candidate_names) != CANONICAL_DISEASES
        or not np.isfinite(scores).all()
        or np.any(scores < 0)
        or not math.isclose(float(scores.sum()), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    ):
        raise ValueError("Partial predictor returned invalid disease scores or labels.")

    candidate_diseases = [
        {"disease": name, "score": float(score)}
        for name, score in zip(candidate_names[:TOP_CANDIDATE_COUNT], scores[:TOP_CANDIDATE_COUNT])
    ]

    # Still return the current ranking at the question limit so a caller can
    # show the provisional differential after the final answer.
    if len(asked_features) >= MAX_FOLLOW_UP_QUESTIONS:
        return {
            "question": None,
            "stop_reason": "follow_up_limit_reached",
            "candidate_diseases": candidate_diseases,
        }

    candidate_map_features: set[str] = set()
    for candidate in candidate_names[:TOP_CANDIDATE_COUNT]:
        candidate_map_features.update(
            feature
            for feature, rank in ASSOCIATION_RANKS[candidate].items()
            if rank <= MAP_ASSOCIATION_TOP_N
        )

    unavailable = {
        feature
        for feature in FEATURES
        if feature_states[feature] is not None or feature in asked_features
    }
    eligible_features = [
        feature
        for feature in FEATURES
        if feature in candidate_map_features and feature not in unavailable
    ]
    if not eligible_features:
        return {
            "question": None,
            "stop_reason": "no_unasked_candidate_mapped_features",
            "candidate_diseases": candidate_diseases,
        }

    # The map supplies P(answer=yes | disease); the current model ranking
    # weights those rates to estimate which yes/no question may be informative.
    disease_order = candidate_names
    disease_weights = scores
    conditional_yes = np.asarray(
        [
            [FEATURE_PROBABILITIES[disease][feature] for feature in eligible_features]
            for disease in disease_order
        ],
        dtype=float,
    )
    p_yes = disease_weights @ conditional_yes
    expected_answer_entropy = disease_weights @ _binary_entropy(conditional_yes)
    information_gain = _binary_entropy(p_yes) - expected_answer_entropy
    best_position = int(np.argmax(information_gain))
    selected_feature = eligible_features[best_position]

    mapped_candidates = [
        {
            "disease": candidate,
            "association_rank": ASSOCIATION_RANKS[candidate][selected_feature],
        }
        for candidate in candidate_names[:TOP_CANDIDATE_COUNT]
        if ASSOCIATION_RANKS[candidate][selected_feature] <= MAP_ASSOCIATION_TOP_N
    ]

    return {
        "question": {
            "feature": selected_feature,
            "text": _question_text(selected_feature),
            "expected_information_gain_nats": float(information_gain[best_position]),
            "mapped_candidate_diseases": mapped_candidates,
        },
        "stop_reason": None,
        "candidate_diseases": candidate_diseases,
    }

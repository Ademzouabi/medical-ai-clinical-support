"""Provisional V2 disease ranking for partially known symptom states.

The fitted classifier receives 47 feature values plus 47 observed-state flags.
Unmentioned symptoms stay unknown and are not converted into known negatives.
Scores are model rankings, not calibrated clinical probabilities or diagnoses.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FEATURE_CONFIG = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_SCOPE_CONFIG = ROOT / "config" / "v2" / "disease_scope.json"
MODEL_ARTIFACT = ROOT / "models" / "v2" / "partial_input_logistic.pkl"

feature_config = json.loads(FEATURE_CONFIG.read_text(encoding="utf-8"))
disease_config = json.loads(DISEASE_SCOPE_CONFIG.read_text(encoding="utf-8"))
FEATURES = [item["name"] for item in feature_config["features"]]
RAW_DISEASE_LABELS = [item["raw_label"] for item in disease_config["diseases"]]
RAW_TO_CANONICAL_LABEL = {
    item["raw_label"]: item["canonical_label"] for item in disease_config["diseases"]
}

if len(FEATURES) != 47 or len(set(FEATURES)) != 47:
    raise ValueError("The V2 feature schema must contain exactly 47 unique features.")
if len(RAW_DISEASE_LABELS) != 36 or len(set(RAW_DISEASE_LABELS)) != 36:
    raise ValueError("The V2 disease scope must contain exactly 36 unique labels.")

_ARTIFACT: dict | None = None


def validate_feature_states(feature_states: dict[str, Optional[int]]) -> None:
    """Require exactly 47 feature states, each integer 0, integer 1, or None."""
    if not isinstance(feature_states, dict):
        raise TypeError("feature_states must be a dictionary.")

    expected = set(FEATURES)
    supplied = set(feature_states)
    missing = sorted(expected - supplied)
    extra = sorted(supplied - expected, key=repr)
    if missing or extra:
        raise ValueError(
            "Feature names must match the V2 schema exactly. "
            f"Missing: {missing}; extra: {extra}."
        )

    invalid = {
        feature: value
        for feature, value in feature_states.items()
        if value is not None and (type(value) is not int or value not in (0, 1))
    }
    if invalid:
        raise ValueError(
            "Feature states must be integer 0, integer 1, or None; "
            f"invalid values: {invalid}."
        )


def _load_artifact() -> dict:
    """Load the fitted model once and ensure it matches the current V2 contract."""
    global _ARTIFACT
    if _ARTIFACT is None:
        if not MODEL_ARTIFACT.exists():
            raise FileNotFoundError(
                "The partial-input V2 model is not built yet. Run "
                "scripts/v2/train_partial_input_logistic.py first."
            )
        artifact = joblib.load(MODEL_ARTIFACT)
        if artifact.get("features") != FEATURES:
            raise ValueError("The saved partial-input model feature order differs from V2 schema.")
        if artifact.get("disease_labels") != RAW_DISEASE_LABELS:
            raise ValueError("The saved partial-input model disease order differs from V2 scope.")
        if artifact.get("raw_to_canonical_label") != RAW_TO_CANONICAL_LABEL:
            raise ValueError("The saved partial-input model disease mapping differs from V2 scope.")

        model = artifact.get("model")
        if model is None or model.n_features_in_ != 2 * len(FEATURES):
            raise ValueError("The saved partial-input model must accept 94 model inputs.")
        if set(model.classes_) != set(RAW_DISEASE_LABELS):
            raise ValueError("The saved model does not contain all 36 approved classes.")
        _ARTIFACT = artifact
    return _ARTIFACT


def predict_partial(
    feature_states: dict[str, Optional[int]], top_k: int = 5
) -> list[dict[str, str | float]]:
    """Rank diseases from known positive/negative symptoms and unknown states.

    Args:
        feature_states: All schema features, with 1=present, 0=explicitly
            denied, and None=unknown/unmentioned.
        top_k: Number of candidates to return, from 1 through 36.

    Returns:
        Ranked canonical disease labels and model scores. Scores are not
        clinically calibrated probabilities.
    """
    validate_feature_states(feature_states)
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an integer.")
    if not 1 <= top_k <= len(RAW_DISEASE_LABELS):
        raise ValueError(f"top_k must be between 1 and {len(RAW_DISEASE_LABELS)}.")

    artifact = _load_artifact()
    values = np.asarray(
        [0 if feature_states[feature] is None else feature_states[feature] for feature in FEATURES],
        dtype=np.int8,
    )
    known = np.asarray(
        [feature_states[feature] is not None for feature in FEATURES], dtype=np.int8
    )
    model_input = np.concatenate([values, known]).reshape(1, -1)

    model = artifact["model"]
    probabilities = model.predict_proba(model_input)[0]
    ranked = sorted(
        zip(model.classes_, probabilities), key=lambda item: float(item[1]), reverse=True
    )
    return [
        {
            "disease": RAW_TO_CANONICAL_LABEL[raw_label],
            "score": float(score),
        }
        for raw_label, score in ranked[:top_k]
    ]


def predict_from_text(text: str, top_k: int = 5) -> dict[str, object]:
    """Run V2 terminology extraction, then rank the resulting partial states."""
    from .terminology_matcher import extract_feature_states

    states = extract_feature_states(text)
    return {
        "feature_states": states,
        "differential": predict_partial(states, top_k=top_k),
    }

"""Generate local, deterministic explanations for V2 model rankings."""

from __future__ import annotations

from .partial_input_logistic_predictor import validate_feature_states


def explain_ranking(
    feature_states: dict[str, int | None],
    differential: list[dict[str, str | float]],
) -> str:
    """Explain the ranking in simple language using a fixed local template."""
    validate_feature_states(feature_states)
    if not differential:
        raise ValueError("A differential is required to explain a ranking.")

    top_disease = differential[0].get("disease")
    if not isinstance(top_disease, str) or not top_disease:
        raise ValueError("The top-ranked differential entry must have a disease name.")

    if not any(value is not None for value in feature_states.values()):
        return (
            "No clear symptom answers were recorded, so this is only a starting list. "
            "It is not a diagnosis."
        )

    return (
        "The model compared the symptom answers recorded here with examples it learned "
        f"from and placed {top_disease} first. These are possible matches, not a diagnosis."
    )

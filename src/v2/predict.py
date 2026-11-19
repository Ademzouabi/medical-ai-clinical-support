"""Guided exercise: build the V2 model prediction adapter.

This module will connect a complete V2 binary feature vector to the already
trained V2 Logistic Regression model. Keep it separate from the V1 predictor.
Write the implementation under each exercise heading; do not change V1 files.
"""


# EXERCISE 1 — Import only the tools this adapter needs
# Add imports for:
#   - Path, so paths can be resolved from this file instead of the shell folder;
#   - json, to read the V2 feature schema and disease scope;
#   - joblib, to load the saved Logistic Regression model;
#   - pandas, to build a one-row DataFrame in the exact training feature order.
# Keep this module small. It is an inference adapter, not a training script.
#
#
from pathlib import Path
import json
import joblib
import pandas as pd

# EXERCISE 2 — Find the repository and the three V2 input artifacts
# This file will live at src/v2/predict.py. Work out how many parent folders
# lead from this file to the project root, then create a ROOT path from __file__.
# From ROOT, define paths to:
#   - config/v2/feature_schema.json
#   - config/v2/disease_scope.json
#   - models/v2/logistic_regression_final.pkl
# The final model artifact is the Logistic Regression model refit on train plus
# validation data. Do not load the MLP artifact or any V1 model here.

ROOT = Path(__file__).resolve().parents[2]
FEATURE_CONFIG = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_SCOPE = ROOT / "config" / "v2" / "disease_scope.json"
LOGISTIC_REGRESSION = ROOT / "models" / "v2" / "logistic_regression_final.pkl"



# EXERCISE 3 — Load the model contract and the model once
# Read both JSON configuration files and load the Logistic Regression model.
# Keep the feature names in exactly the order listed in feature_schema.json.
# Build a lookup from each raw disease label to its canonical_label using
# disease_scope.json. The model returns raw labels in model.classes_; the app
# should display the corresponding canonical label.
# Load these artifacts once when the module is initialized, not every time a
# user requests a prediction.

feature_config = json.loads(FEATURE_CONFIG.read_text(encoding="utf-8"))
disease_scope = json.loads(DISEASE_SCOPE.read_text(encoding="utf-8"))

# Keep the model's input columns in the exact order used during training.
FEATURES = [feature["name"] for feature in feature_config["features"]]

# The classifier predicts raw dataset labels; use this lookup for readable output.
RAW_TO_CANONICAL_LABEL = {
    disease["raw_label"]: disease["canonical_label"]
    for disease in disease_scope["diseases"]
}

# Load the fitted estimator once when this adapter module is imported.
model = joblib.load(LOGISTIC_REGRESSION)


# EXERCISE 4 — Write a small input-validation helper
# Create a helper that receives the user's feature-state dictionary and checks:
#   1. Every one of the 47 schema feature names is present.
#   2. No unexpected feature names are present.
#   3. Every value is an integer 0 or 1. Reject None, UNKNOWN, strings, and bools.
# Do not fill missing values with 0. An unresolved feature is not evidence that
# the symptom is absent; the caller must resolve it before using this adapter.
# Raise a clear ValueError that identifies missing, extra, or invalid features.

def validation_helper(feature_states):
    """Require exactly the schema features, each with an integer 0 or 1."""
    if not isinstance(feature_states, dict):
        raise TypeError("Feature states must be provided as a dictionary.")

    expected_features = set(FEATURES)
    supplied_features = set(feature_states)
    missing_features = sorted(expected_features - supplied_features)
    extra_features = sorted(supplied_features - expected_features)

    if missing_features or extra_features:
        raise ValueError(
            f"Feature names do not match the V2 schema. "
            f"Missing: {missing_features}; extra: {extra_features}."
        )

    invalid_values = {
        feature: value
        for feature, value in feature_states.items()
        if type(value) is not int or value not in (0, 1)
    }
    if invalid_values:
        raise ValueError(
            "Every feature must be an integer 0 or 1; invalid values: "
            f"{invalid_values}."
        )


# EXERCISE 5 — Implement the prediction function
# Create a function that accepts the feature-state dictionary and returns a
# ranked list of disease results.
#   - Call your validation helper first.
#   - Arrange the 47 values using the schema's feature order, not dictionary order.
#   - Put those values in a one-row pandas DataFrame with matching column names.
#   - Call the loaded model's predict_proba method exactly once for that row.
#   - Pair each probability with the matching entry in model.classes_.
#   - Translate each raw class label to its canonical display label.
#   - Sort from highest score to lowest and return plain Python values, for example
#     {"disease": "Pneumonia", "score": 0.42}.
# Treat score as a model ranking score. Do not describe it as calibrated clinical
# confidence or as confirmation that a person has a disease.

def predict_differential(feature_states):
    """Return disease candidates ranked for one complete V2 feature vector."""
    validation_helper(feature_states)

    # Rebuild the row in the exact order the fitted model expects.
    ordered_values = [feature_states[feature] for feature in FEATURES]
    input_row = pd.DataFrame([ordered_values], columns=FEATURES)

    # Ask the fitted model for one probability per class, exactly once.
    probabilities = model.predict_proba(input_row)[0]
    if len(model.classes_) != len(probabilities):
        raise RuntimeError("The model returned a different number of scores and classes.")

    # Convert raw dataset labels to display labels and NumPy scores to Python floats.
    results = []
    for raw_label, probability in zip(model.classes_, probabilities):
        if raw_label not in RAW_TO_CANONICAL_LABEL:
            raise RuntimeError(f"The model returned an unmapped disease label: {raw_label!r}.")
        results.append(
            {
                "disease": RAW_TO_CANONICAL_LABEL[raw_label],
                "score": float(probability),
            }
        )

    results.sort(key=lambda result: result["score"], reverse=True)
    return results

# EXERCISE 6 — Add a small, safe manual usage example
# Under an if __name__ == "__main__" guard, you may create one complete example
# containing exactly the 47 feature names and integer 0/1 values, then print the
# top few ranked results. This is only a smoke check of the adapter's input/output
# shape; it is not a clinical example and must not change or retrain the model.
# Keep this example out of module initialization so importing the API has no
# unexpected prediction side effects.

if __name__ == "__main__":
    # All-zero input checks formatting and validation only; it has no clinical meaning.
    example_features = {feature: 0 for feature in FEATURES}
    example_results = predict_differential(example_features)

    print("V2 adapter smoke example (not a clinical case)")
    for rank, result in enumerate(example_results[:5], start=1):
        print(f"{rank}. {result['disease']} (score: {result['score']:.4f})")

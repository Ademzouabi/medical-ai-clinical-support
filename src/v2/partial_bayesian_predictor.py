"""Rank V2 diseases from partially known feature states.

This standalone prototype estimates Bernoulli Naive Bayes parameters from the
V2 training partition and omits unknown features from each user's likelihood.
Its scores rely on a conditional-independence assumption and are provisional
model rankings, not calibrated clinical probabilities or diagnoses.
"""

from pathlib import Path
import json
import math

import pandas as pd


# EXERCISE 1 — Point this module at the approved V2 artifacts
# This file lives in src/v2/, so calculate the project root from __file__.
# Then define paths to:
#   - config/v2/feature_schema.json
#   - config/v2/disease_scope.json
#   - data/processed/v2/train.csv
# Use train.csv only to estimate disease and feature probabilities.
# Do not read validation.csv or test.csv in this predictor.

ROOT = Path(__file__).resolve().parents[2]
FEATURE_CONFIG = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_SCOPE_CONFIG = ROOT / "config" / "v2" / "disease_scope.json"
TRAIN_CSV = ROOT / "data" / "processed" / "v2" / "train.csv"
DISEASE_FEATURE_MAP_JSON = ROOT / "reports" / "v2" / "disease_feature_map.json"

# EXERCISE 2 — Load the V2 contract once
# Read the feature schema and disease scope JSON files.
# Save the feature names in the exact order in feature_schema.json.
# Build a mapping from each raw disease label to its canonical_label.
# The processed dataset's target column is named "disease" and contains the
# raw labels listed in disease_scope.json.
# Add checks that the schema contains 47 unique features and the scope contains
# the approved 36 disease labels.
feature_config = json.loads(FEATURE_CONFIG.read_text(encoding="utf-8"))
disease_config = json.loads(DISEASE_SCOPE_CONFIG.read_text(encoding="utf-8"))

TARGET_COLUMN = feature_config["target_column"]
FEATURES = [feature["name"] for feature in feature_config["features"]]
DISEASE_ENTRIES = disease_config["diseases"]
RAW_DISEASE_LABELS = [disease["raw_label"] for disease in DISEASE_ENTRIES]
RAW_TO_CANONICAL_LABEL = {
    disease["raw_label"]: disease["canonical_label"]
    for disease in DISEASE_ENTRIES
}

# Fail immediately if either configuration stops matching the accepted V2 size.
if len(FEATURES) != 47 or len(set(FEATURES)) != 47:
    raise ValueError("The V2 feature schema must contain exactly 47 unique features.")
if len(RAW_DISEASE_LABELS) != 36 or len(set(RAW_DISEASE_LABELS)) != 36:
    raise ValueError("The V2 disease scope must contain exactly 36 unique raw labels.")
if len(RAW_TO_CANONICAL_LABEL) != 36:
    raise ValueError("Every approved V2 raw disease label must map to one canonical label.")
if TARGET_COLUMN != "disease" or disease_config["target_column"] != TARGET_COLUMN:
    raise ValueError("The V2 processed target column must be named 'disease'.")

# EXERCISE 3 — Read and validate the training partition
# Validate the table here and reuse the same checks before parameter estimation.
# Before estimating anything, confirm:
#   1. The CSV has exactly "disease" plus the 47 schema features.
#   2. Every disease value belongs to the raw labels in disease_scope.json.
#   3. Every training feature is non-missing and contains only integer 0 or 1.
#   4. All 36 approved disease classes occur in the training partition.
# Return the validated DataFrame. Do not silently drop rows or repair values.

def validate_training_data(training_data):
    """Reject a malformed training table without silently repairing it."""
    if not isinstance(training_data, pd.DataFrame):
        raise TypeError("training_data must be a pandas DataFrame.")
    if training_data.empty:
        raise ValueError("V2 training data is empty.")

    expected_columns = [TARGET_COLUMN, *FEATURES]

    if training_data.columns.tolist() != expected_columns:
        raise ValueError(
            "V2 train.csv columns must be exactly 'disease' followed by the 47 "
            "schema features in schema order."
        )

    if training_data[TARGET_COLUMN].isna().any():
        raise ValueError("V2 train.csv contains missing disease labels.")

    found_labels = set(training_data[TARGET_COLUMN].unique())
    unexpected_labels = found_labels - set(RAW_DISEASE_LABELS)
    missing_labels = set(RAW_DISEASE_LABELS) - found_labels
    if unexpected_labels or missing_labels:
        raise ValueError(
            "V2 training labels do not match the approved 36-class scope. "
            f"Unexpected: {sorted(unexpected_labels)}; "
            f"missing: {sorted(missing_labels)}."
        )

    feature_values = training_data[FEATURES]
    if feature_values.isna().any().any():
        missing_by_feature = feature_values.columns[
            feature_values.isna().any()
        ].tolist()
        raise ValueError(
            f"V2 train.csv has missing values in feature columns: {missing_by_feature}."
        )

    non_numeric = [
        feature
        for feature in FEATURES
        if not pd.api.types.is_numeric_dtype(feature_values[feature].dtype)
        or pd.api.types.is_bool_dtype(feature_values[feature].dtype)
    ]
    if non_numeric:
        raise ValueError(
            f"V2 training features must be numeric binary columns: {non_numeric}."
        )

    non_binary = [
        feature
        for feature in FEATURES
        if not feature_values[feature].isin([0, 1]).all()
    ]
    if non_binary:
        raise ValueError(
            f"V2 training features contain values outside 0/1: {non_binary}."
        )

    return training_data


def load_training_data():
    """Read and validate only the saved V2 training partition."""
    return validate_training_data(pd.read_csv(TRAIN_CSV))


# EXERCISE 4 — Estimate the Bernoulli Naive Bayes parameters
# Write a function that accepts the validated training DataFrame and a positive
# smoothing value alpha (start with alpha=1.0).
# For every disease, calculate its training prior P(disease).
# For every disease-feature pair, estimate the chance that the feature is 1:
#
#   P(feature=1 | disease) = (number of 1s + alpha)
#                            / (number of rows for disease + 2 * alpha)
#
# This is Laplace/Beta smoothing. Store the estimated values and feature order
# in a clear structure returned by the function. Keep all calculations based on
# train.csv only; do not choose alpha by looking at test results.

def fit_parameters(training_data, alpha=1.0):
    """Estimate priors and load checked feature likelihoods from the V2 map.

    The map's P(feature=1 | disease) values are the Bernoulli likelihoods used
    here. Its association ranks are for inspection and later question selection;
    they are not added as a second evidence term (which would double-count).
    """
    training_data = validate_training_data(training_data)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError("alpha must be a positive finite number.")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a positive finite number.")

    # Reject a missing or stale map instead of silently scoring from different
    # disease-feature relationships than the ones being inspected.
    association_map = json.loads(
        DISEASE_FEATURE_MAP_JSON.read_text(encoding="utf-8")
    )
    if association_map.get("source_partition") != "data/processed/v2/train.csv":
        raise ValueError("The disease-feature map must be built from V2 train.csv.")
    if association_map.get("training_rows") != len(training_data):
        raise ValueError(
            "The disease-feature map does not match the training row count; "
            "rerun scripts/v2/build_disease_feature_map.py."
        )
    if association_map.get("smoothing_alpha") != float(alpha):
        raise ValueError(
            "The disease-feature map uses a different smoothing alpha; "
            "regenerate it with the desired alpha before fitting."
        )
    if association_map.get("feature_order") != FEATURES:
        raise ValueError("The disease-feature map feature order differs from the V2 schema.")

    mapped_diseases = association_map.get("diseases")
    expected_canonical_labels = {
        RAW_TO_CANONICAL_LABEL[label] for label in RAW_DISEASE_LABELS
    }
    if not isinstance(mapped_diseases, dict) or set(mapped_diseases) != expected_canonical_labels:
        raise ValueError("The disease-feature map must contain all 36 approved diseases.")

    total_rows = len(training_data)
    class_priors = {}
    feature_probabilities = {}

    for raw_label in RAW_DISEASE_LABELS:
        disease_rows = training_data.loc[training_data[TARGET_COLUMN] == raw_label, FEATURES]
        class_count = len(disease_rows)
        if class_count == 0:
            raise ValueError(f"No training rows found for disease {raw_label!r}.")

        # The empirical class frequency is the prior because all 36 classes
        # are required to be represented in the approved training partition.
        class_priors[raw_label] = class_count / total_rows

        # Use mapped class-conditional likelihoods after verifying their counts
        # against the exact training rows supplied to this function.
        present_counts = disease_rows.sum(axis=0)
        canonical_label = RAW_TO_CANONICAL_LABEL[raw_label]
        mapped_records = mapped_diseases[canonical_label]
        if not isinstance(mapped_records, list) or len(mapped_records) != len(FEATURES):
            raise ValueError(
                f"Disease-feature map for {canonical_label!r} must contain 47 features."
            )
        records_by_feature = {record.get("feature"): record for record in mapped_records}
        if set(records_by_feature) != set(FEATURES):
            raise ValueError(
                f"Disease-feature map for {canonical_label!r} has missing or extra features."
            )

        probabilities_for_disease = {}
        for feature in FEATURES:
            record = records_by_feature[feature]
            positive_count = int(present_counts[feature])
            if record.get("disease_rows") != class_count:
                raise ValueError(
                    f"Map support for {canonical_label!r} does not match train.csv."
                )
            if record.get("positive_rows_in_disease") != positive_count:
                raise ValueError(
                    f"Map count for {canonical_label!r}/{feature!r} is stale; "
                    "rerun scripts/v2/build_disease_feature_map.py."
                )

            probability = record.get("p_feature_given_disease")
            expected_probability = (positive_count + alpha) / (class_count + 2 * alpha)
            if (
                isinstance(probability, bool)
                or not isinstance(probability, (int, float))
                or not math.isfinite(probability)
                or not 0 < probability < 1
                or not math.isclose(
                    probability, expected_probability, rel_tol=1e-12, abs_tol=1e-12
                )
            ):
                raise ValueError(
                    f"Invalid or stale mapped probability for {canonical_label!r}/{feature!r}."
                )
            probabilities_for_disease[feature] = float(probability)

        feature_probabilities[raw_label] = probabilities_for_disease

    return {
        "features": FEATURES.copy(),
        "disease_labels": RAW_DISEASE_LABELS.copy(),
        "class_priors": class_priors,
        "feature_probabilities": feature_probabilities,
        "alpha": float(alpha),
        "association_map_path": str(DISEASE_FEATURE_MAP_JSON),
    }


# EXERCISE 5 — Validate the incoming partial feature dictionary
# The helper checks a user's dictionary before scoring:
#   1. It contains exactly the 47 schema feature names.
#   2. Each value is the integer 0, the integer 1, or None.
#   3. Reject bool values even though Python treats bool as a kind of integer.
# Do not fill missing keys with None and do not convert None to 0. The matcher
# is expected to provide all 47 keys and use None for unresolved states.
# Raise a clear error that tells us which key or value was invalid.

def validate_feature_states(feature_states):
    """Require one explicit 0, 1, or None state for every V2 feature."""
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


# EXERCISE 6 — Score each disease using only observed features
# The prediction function accepts feature_states, fitted parameters,
# and top_k (default 5). For each disease, start with log(P(disease)).
# Then visit features in schema order:
#   - If the state is 1, add log(P(feature=1 | disease)).
#   - If the state is 0, add log(1 - P(feature=1 | disease)).
#   - If the state is None, add nothing for that feature.
#
# Skipping None is the key rule: summing over both possible values of an
# unobserved Bernoulli feature contributes 1, so it gives no evidence either
# for or against a disease. Never substitute zero for an unknown state.
#
# Calculate in log space to avoid multiplying many tiny probabilities. Convert
# the disease log-scores into normalized scores with a numerically stable
# softmax (subtract the largest log-score before calling exp).
# Return the highest top_k results as plain Python values, for example:
#   {"disease": "Pneumonia", "score": 0.12}
# Translate raw disease labels to canonical labels before returning them.
# These are Naive Bayes ranking probabilities under a feature-independence
# assumption; do not present them as clinical certainty or a diagnosis.

def predict_partial(feature_states, model_parameters, top_k=5):
    """Return a ranked provisional differential from known feature states."""
    validate_feature_states(feature_states)
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an integer.")
    if not 1 <= top_k <= len(RAW_DISEASE_LABELS):
        raise ValueError(f"top_k must be between 1 and {len(RAW_DISEASE_LABELS)}.")

    if model_parameters.get("features") != FEATURES:
        raise ValueError("Model parameters were estimated for a different feature order.")
    if model_parameters.get("disease_labels") != RAW_DISEASE_LABELS:
        raise ValueError("Model parameters were estimated for a different disease scope.")

    class_priors = model_parameters["class_priors"]
    feature_probabilities = model_parameters["feature_probabilities"]
    log_scores = {}

    for raw_label in RAW_DISEASE_LABELS:
        prior = class_priors[raw_label]
        if not math.isfinite(prior) or prior <= 0:
            raise ValueError(f"Invalid prior probability for disease {raw_label!r}.")
        score = math.log(prior)

        for feature in FEATURES:
            state = feature_states[feature]
            if state is None:
                # Marginalizing this unobserved feature contributes log(1) = 0.
                continue

            probability_present = feature_probabilities[raw_label][feature]
            if not 0 < probability_present < 1:
                raise ValueError(
                    f"Invalid Bernoulli probability for {raw_label!r}, {feature!r}."
                )
            if state == 1:
                score += math.log(probability_present)
            else:
                score += math.log1p(-probability_present)

        log_scores[raw_label] = score

    # Stable softmax: subtracting the maximum keeps exponentials in a safe range.
    maximum_log_score = max(log_scores.values())
    exponentials = {
        raw_label: math.exp(score - maximum_log_score)
        for raw_label, score in log_scores.items()
    }
    normalizer = math.fsum(exponentials.values())
    if not math.isfinite(normalizer) or normalizer <= 0:
        raise RuntimeError("Could not normalize the disease scores.")

    results = [
        {
            "disease": RAW_TO_CANONICAL_LABEL[raw_label],
            "score": float(exponentials[raw_label] / normalizer),
        }
        for raw_label in RAW_DISEASE_LABELS
    ]
    results.sort(key=lambda result: result["score"], reverse=True)
    return results[:top_k]


# EXERCISE 7 — Add safe, focused checks before connecting the matcher
# Check the following behaviors using small inputs you construct yourself:
#   - An all-None vector produces the training class priors (no symptom evidence).
#   - A feature set to 1 uses P(feature=1 | disease).
#   - A feature set to 0 uses 1 - P(feature=1 | disease).
#   - A None feature contributes nothing, while an observed 0 or 1 contributes
#     the matching Bernoulli likelihood for that feature.
#   - Missing keys, extra keys, strings, booleans, and values outside 0/1/None
#     are rejected.
#   - Every returned score is finite, between 0 and 1, and all 36 scores sum to 1
#     before you truncate the displayed list to top_k.
# Keep these checks separate from model fitting, and do not read the test set.

def run_self_checks(model_parameters):
    """Check probability math and invalid-input handling without test data."""
    all_unknown = {feature: None for feature in FEATURES}
    all_unknown_results = predict_partial(
        all_unknown, model_parameters, top_k=len(RAW_DISEASE_LABELS)
    )
    prior_results = {
        result["disease"]: result["score"] for result in all_unknown_results
    }
    for raw_label, prior in model_parameters["class_priors"].items():
        canonical_label = RAW_TO_CANONICAL_LABEL[raw_label]
        if not math.isclose(prior_results[canonical_label], prior, rel_tol=1e-12):
            raise AssertionError("An all-unknown input should reproduce the class priors.")

    total_probability = math.fsum(result["score"] for result in all_unknown_results)
    if not math.isclose(total_probability, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError("The full disease ranking must sum to 1.")
    if any(
        not math.isfinite(result["score"]) or not 0 <= result["score"] <= 1
        for result in all_unknown_results
    ):
        raise AssertionError("Every disease score must be finite and between 0 and 1.")

    # Verify that present, absent, and unknown use the correct likelihood factors.
    observed_feature = FEATURES[0]
    for state in (0, 1):
        one_known = all_unknown.copy()
        one_known[observed_feature] = state
        actual = predict_partial(one_known, model_parameters, top_k=36)
        actual_by_label = {result["disease"]: result["score"] for result in actual}

        unnormalized = {}
        for raw_label in RAW_DISEASE_LABELS:
            prior = model_parameters["class_priors"][raw_label]
            present_probability = model_parameters["feature_probabilities"][raw_label][observed_feature]
            likelihood = present_probability if state == 1 else 1 - present_probability
            unnormalized[raw_label] = prior * likelihood
        denominator = math.fsum(unnormalized.values())
        for raw_label, numerator in unnormalized.items():
            canonical_label = RAW_TO_CANONICAL_LABEL[raw_label]
            expected = numerator / denominator
            if not math.isclose(actual_by_label[canonical_label], expected, rel_tol=1e-12):
                raise AssertionError(f"Incorrect Bernoulli likelihood for state {state}.")

    # Invalid dictionaries must fail clearly rather than receiving guessed values.
    invalid_inputs = []
    missing_key = all_unknown.copy()
    missing_key.pop(FEATURES[0])
    invalid_inputs.append(missing_key)
    extra_key = all_unknown | {"unapproved_feature": 1}
    invalid_inputs.append(extra_key)
    for invalid_value in ("1", True, 2, -1):
        bad_value = all_unknown.copy()
        bad_value[FEATURES[0]] = invalid_value
        invalid_inputs.append(bad_value)
    for bad_input in invalid_inputs:
        try:
            validate_feature_states(bad_input)
        except (TypeError, ValueError):
            continue
        raise AssertionError("An invalid feature-state dictionary was accepted.")

    return True


# EXERCISE 8 — Add a manual example under this guard
# Build a 47-key dictionary initialized to None, then set only two or three
# clearly stated features to 1 or 0. Fit from train.csv and print the top five.
# Label the output as a software example, not a medical recommendation.
# Importing this module must not read the CSV or run a prediction automatically.

if __name__ == "__main__":
    train = load_training_data()
    parameters = fit_parameters(train)
    run_self_checks(parameters)

    # This intentionally incomplete synthetic vector is a software example only.
    example_features = {feature: None for feature in FEATURES}
    example_features["fever"] = 1
    example_features["cough"] = 1
    example_results = predict_partial(example_features, parameters, top_k=5)

    print("V2 partial Bernoulli Naive Bayes example (not medical advice)")
    for rank, result in enumerate(example_results, start=1):
        print(f"{rank}. {result['disease']} (score: {result['score']:.4f})")

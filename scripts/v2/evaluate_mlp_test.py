"""Evaluate the frozen V2 MLP configuration on the test split once.

The test split has already been used in earlier model comparisons, so this report
is exploratory and is not an independent final estimate of generalization.
"""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.neural_network import MLPClassifier


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "v2"
FEATURE_SCHEMA = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_SCOPE = ROOT / "config" / "v2" / "disease_scope.json"
SPLIT_AUDIT = DATA_DIR / "split_audit.json"
STANDARDIZED_FILE = DATA_DIR / "standardized.csv"
TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
TEST_FILE = DATA_DIR / "test.csv"
TUNING_REPORT = ROOT / "data" / "evaluation" / "v2" / "mlp_tuned_validation.json"
MODEL_FILE = ROOT / "models" / "v2" / "mlp_tuned_final.pkl"
EVALUATION_DIR = ROOT / "data" / "evaluation" / "v2"
REPORT_FILE = EVALUATION_DIR / "mlp_tuned_test.json"
PREDICTIONS_FILE = EVALUATION_DIR / "mlp_tuned_test_predictions.csv"


def checksum(file_path):
    """Return a SHA-256 digest so the report identifies its exact inputs."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_partition(frame, name, expected_columns, features, target, labels):
    """Check schema, labels, and binary features before model fitting/scoring."""
    if frame.empty or frame.columns.tolist() != expected_columns:
        raise ValueError(f"{name} is empty or its columns/order do not match V2.")
    if frame[target].isna().any() or not set(frame[target]).issubset(set(labels)):
        raise ValueError(f"{name} contains missing or out-of-scope disease labels.")
    if frame[features].isna().any().any():
        raise ValueError(f"{name} contains missing feature values.")
    if not frame[features].isin([0, 1]).all().all():
        raise ValueError(f"{name} features contain values other than 0 or 1.")


def vector_groups(frame, features):
    """Identify rows by symptom vector only, excluding their disease labels."""
    return set(frame[features].itertuples(index=False, name=None))


def main():
    feature_schema = json.loads(FEATURE_SCHEMA.read_text(encoding="utf-8"))
    disease_scope = json.loads(DISEASE_SCOPE.read_text(encoding="utf-8"))
    split_audit = json.loads(SPLIT_AUDIT.read_text(encoding="utf-8"))
    tuning_report = json.loads(TUNING_REPORT.read_text(encoding="utf-8"))

    target = feature_schema["target_column"]
    features = [entry["name"] for entry in feature_schema["features"]]
    labels = [entry["raw_label"] for entry in disease_scope["diseases"]]
    expected_columns = [target, *features]
    if len(features) != 47 or len(set(features)) != 47:
        raise ValueError("Expected exactly 47 unique V2 features.")
    if len(labels) != 36 or len(set(labels)) != 36:
        raise ValueError("Expected exactly 36 unique V2 disease labels.")
    if tuning_report.get("model") != "MLPClassifier":
        raise ValueError("The tuning report is not for the expected MLP model.")
    if tuning_report.get("feature_order") != features or tuning_report.get("disease_labels") != labels:
        raise ValueError("The tuning report does not match the current V2 contract.")

    # Verify that the data and configuration still match the recorded split audit.
    checks = split_audit.get("checks", {})
    if checks.get("saved_vector_groups_do_not_overlap") is not True:
        raise ValueError("Split audit does not confirm vector-group isolation.")
    for path, key in (
        (STANDARDIZED_FILE, "standardized_sha256"),
        (FEATURE_SCHEMA, "feature_schema_sha256"),
        (DISEASE_SCOPE, "disease_scope_sha256"),
    ):
        if checksum(path) != split_audit.get(key):
            raise ValueError(f"Split audit checksum mismatch for {path.name}.")

    # Fit the selected settings on all development data, then score test once.
    train = pd.read_csv(TRAIN_FILE, low_memory=False)
    validation = pd.read_csv(VALIDATION_FILE, low_memory=False)
    test = pd.read_csv(TEST_FILE, low_memory=False)
    for name, frame in (("Training", train), ("Validation", validation), ("Test", test)):
        validate_partition(frame, name, expected_columns, features, target, labels)
    if set(train[target]) != set(labels) or set(validation[target]) != set(labels):
        raise ValueError("Train and validation must each contain all 36 diseases.")

    missing_labels = sorted(set(labels) - set(test[target]))
    if set(missing_labels) != {"gout", "carpal tunnel syndrome"}:
        raise ValueError(f"Unexpected diseases without test support: {missing_labels}.")
    if checks.get("test_contains_34_diseases") is not True:
        raise ValueError("Split audit does not confirm 34 supported test diseases.")

    train_groups = vector_groups(train, features)
    validation_groups = vector_groups(validation, features)
    test_groups = vector_groups(test, features)
    if train_groups & validation_groups or train_groups & test_groups or validation_groups & test_groups:
        raise ValueError("An identical symptom vector crosses data partitions.")

    development = pd.concat([train, validation], ignore_index=True)
    selected = tuning_report["best_parameters"]
    model = MLPClassifier(
        activation=selected["activation"],
        hidden_layer_sizes=tuple(selected["hidden_layer_sizes"]),
        alpha=selected["alpha"],
        learning_rate_init=selected["learning_rate_init"],
        solver="adam",
        max_iter=500,
        random_state=42,
        early_stopping=False,
    )
    model.fit(development[features], development[target])
    predictions = model.predict(test[features])

    supported_labels = [label for label in labels if label not in missing_labels]
    metrics = {
        "accuracy": float(accuracy_score(test[target], predictions)),
        "macro_f1_supported_test_diseases": float(
            f1_score(
                test[target], predictions, labels=supported_labels,
                average="macro", zero_division=0,
            )
        ),
        "macro_f1_all_36_diseases": float(
            f1_score(
                test[target], predictions, labels=labels,
                average="macro", zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(test[target], predictions, average="weighted", zero_division=0)
        ),
    }
    support = {label: int((test[target] == label).sum()) for label in labels}
    per_disease = classification_report(
        test[target], predictions, labels=labels,
        output_dict=True, zero_division=0,
    )

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    prediction_frame = test.copy()
    prediction_frame["predicted_disease"] = predictions
    prediction_frame.to_csv(PREDICTIONS_FILE, index=False)

    report = {
        "model": "MLPClassifier",
        "purpose": "Exploratory test evaluation; the test split was used in earlier model comparisons.",
        "selected_parameters": model.get_params(),
        "selected_from_validation_report": tuning_report["best_parameters"],
        "development_rows": int(len(development)),
        "test_rows": int(len(test)),
        "training_iterations": int(model.n_iter_),
        "max_iter": int(model.max_iter),
        "feature_count": len(features),
        "feature_order": features,
        "disease_labels": labels,
        "test_support_by_disease": support,
        "diseases_without_test_support": missing_labels,
        "metrics": metrics,
        "classification_report": per_disease,
        "input_sha256": {
            "train_csv": checksum(TRAIN_FILE),
            "validation_csv": checksum(VALIDATION_FILE),
            "test_csv": checksum(TEST_FILE),
            "standardized_csv": checksum(STANDARDIZED_FILE),
            "feature_schema": checksum(FEATURE_SCHEMA),
            "disease_scope": checksum(DISEASE_SCOPE),
            "split_audit": checksum(SPLIT_AUDIT),
            "tuning_report": checksum(TUNING_REPORT),
        },
        "test_used_for_mlp_tuning": False,
        "test_previously_used_for_other_model_comparisons": True,
        "independent_final_benchmark": False,
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("V2 tuned MLP test evaluation complete")
    print(f"Development rows:            {len(development):,}")
    print(f"Test rows:                   {len(test):,}")
    print(f"Accuracy:                    {metrics['accuracy']:.4f}")
    print(f"Macro F1 (supported diseases): {metrics['macro_f1_supported_test_diseases']:.4f}")
    print(f"Macro F1 (all 36 diseases):   {metrics['macro_f1_all_36_diseases']:.4f}")
    print(f"Weighted F1:                  {metrics['weighted_f1']:.4f}")
    print(f"No test support:              {', '.join(missing_labels)}")
    print(f"Final model saved to:         {MODEL_FILE}")
    print(f"Report saved to:              {REPORT_FILE}")
    print(f"Predictions saved to:         {PREDICTIONS_FILE}")
    print("Independent final benchmark: no (test was previously used for comparisons)")


if __name__ == "__main__":
    main()

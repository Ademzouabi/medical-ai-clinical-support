"""Fit the selected V2 Logistic Regression on train + validation, then test once."""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score


# Resolve paths from the repository so this script works from any working directory.
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "v2"
FEATURE_CONFIG = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_CONFIG = ROOT / "config" / "v2" / "disease_scope.json"
SPLIT_AUDIT = DATA_DIR / "split_audit.json"
STANDARDIZED_FILE = DATA_DIR / "standardized.csv"
TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
TEST_FILE = DATA_DIR / "test.csv"
MODEL_FILE = ROOT / "models" / "v2" / "logistic_regression_final.pkl"
EVALUATION_DIR = ROOT / "data" / "evaluation" / "v2"
REPORT_FILE = EVALUATION_DIR / "logistic_regression_final_test.json"
PREDICTIONS_FILE = EVALUATION_DIR / "logistic_regression_final_test_predictions.csv"


# Hash source files so the final report records exactly which data/configuration
# was used, and verify the audited inputs before fitting or scoring anything.
def checksum(file_path):
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_partition(frame, name, expected_columns, features, target, expected_labels):
    """Reject malformed partitions while allowing a class to be absent in test."""
    if frame.columns.tolist() != expected_columns:
        raise ValueError(f"{name} columns/order do not match the V2 schema.")
    if frame.empty:
        raise ValueError(f"{name} partition is empty.")
    if frame[target].isna().any():
        raise ValueError(f"{name} contains a missing disease label.")
    if not set(frame[target]).issubset(set(expected_labels)):
        raise ValueError(f"{name} contains a disease label outside the V2 scope.")
    if frame[features].isna().any().any():
        raise ValueError(f"{name} contains missing feature values.")
    if not frame[features].isin([0, 1]).all().all():
        raise ValueError(f"{name} features contain values other than 0 or 1.")


def vector_groups(frame, features):
    """Return exact symptom vectors without disease labels, for leakage checks."""
    return set(frame[features].itertuples(index=False, name=None))


def main():
    # Load the accepted V2 schema, disease scope, and split audit.
    feature_schema = json.loads(FEATURE_CONFIG.read_text(encoding="utf-8"))
    disease_scope = json.loads(DISEASE_CONFIG.read_text(encoding="utf-8"))
    split_audit = json.loads(SPLIT_AUDIT.read_text(encoding="utf-8"))

    target = feature_schema["target_column"]
    features = [item["name"] for item in feature_schema["features"]]
    expected_columns = [target, *features]
    expected_labels = [item["raw_label"] for item in disease_scope["diseases"]]

    if len(features) != 47 or len(set(features)) != 47:
        raise ValueError("The V2 schema must contain 47 unique features.")
    if len(expected_labels) != 36 or len(set(expected_labels)) != 36:
        raise ValueError("The V2 disease scope must contain 36 unique raw labels.")

    # The actual split audit stores these confirmations under "checks" and
    # stores the three SHA-256 values at the top level.
    audit_checks = split_audit.get("checks", {})
    if audit_checks.get("saved_vector_groups_do_not_overlap") is not True:
        raise ValueError("The split audit does not confirm vector-group isolation.")
    if audit_checks.get("all_diseases_present_in_train_and_validation") is not True:
        raise ValueError("The split audit does not confirm full train/validation class support.")
    if checksum(STANDARDIZED_FILE) != split_audit.get("standardized_sha256"):
        raise ValueError("standardized.csv does not match the split audit checksum.")
    if checksum(FEATURE_CONFIG) != split_audit.get("feature_schema_sha256"):
        raise ValueError("The feature schema does not match the split audit checksum.")
    if checksum(DISEASE_CONFIG) != split_audit.get("disease_scope_sha256"):
        raise ValueError("The disease scope does not match the split audit checksum.")

    # Load and validate every partition before fitting. Test data is only used
    # after the final model is fit on train + validation.
    train = pd.read_csv(TRAIN_FILE, low_memory=False)
    validation = pd.read_csv(VALIDATION_FILE, low_memory=False)
    test = pd.read_csv(TEST_FILE, low_memory=False)
    for frame, name in (
        (train, "Training"),
        (validation, "Validation"),
        (test, "Test"),
    ):
        validate_partition(frame, name, expected_columns, features, target, expected_labels)

    if set(train[target]) != set(expected_labels):
        raise ValueError("Training partition must contain all 36 diseases.")
    if set(validation[target]) != set(expected_labels):
        raise ValueError("Validation partition must contain all 36 diseases.")

    missing_test_labels = sorted(set(expected_labels) - set(test[target]))
    expected_missing_labels = {"gout", "carpal tunnel syndrome"}
    if set(missing_test_labels) != expected_missing_labels:
        raise ValueError(
            "Unexpected test class support: expected only Gout and Carpal Tunnel "
            f"Syndrome to be absent, found {missing_test_labels}."
        )
    if audit_checks.get("test_contains_34_diseases") is not True:
        raise ValueError("The split audit does not confirm 34 diseases in test.")

    # Independently verify exact symptom vectors do not cross any partition.
    train_groups = vector_groups(train, features)
    validation_groups = vector_groups(validation, features)
    test_groups = vector_groups(test, features)
    if train_groups & validation_groups:
        raise ValueError("An exact symptom vector appears in train and validation.")
    if train_groups & test_groups:
        raise ValueError("An exact symptom vector appears in train and test.")
    if validation_groups & test_groups:
        raise ValueError("An exact symptom vector appears in validation and test.")

    # Refit the already-selected validation winner on all development data.
    # DataFrame.concat replaces the deprecated DataFrame.append method.
    train_validation = pd.concat([train, validation], ignore_index=True)
    x_train = train_validation[features]
    y_train = train_validation[target]

    model = LogisticRegression(
        C=1.0,
        class_weight=None,
        solver="lbfgs",
        max_iter=5000,
        random_state=42,
    )
    model.fit(x_train, y_train)

    # This is the one final evaluation on the previously untouched test set.
    predictions = model.predict(test[features])
    accuracy = float(accuracy_score(test[target], predictions))
    macro_f1_all_36 = float(
        f1_score(
            test[target],
            predictions,
            labels=expected_labels,
            average="macro",
            zero_division=0,
        )
    )
    supported_labels = [label for label in expected_labels if label not in missing_test_labels]
    macro_f1_supported_34 = float(
        f1_score(
            test[target],
            predictions,
            labels=supported_labels,
            average="macro",
            zero_division=0,
        )
    )
    weighted_f1 = float(
        f1_score(test[target], predictions, average="weighted", zero_division=0)
    )
    per_disease_report = classification_report(
        test[target],
        predictions,
        labels=expected_labels,
        output_dict=True,
        zero_division=0,
    )
    test_support = {
        label: int((test[target] == label).sum()) for label in expected_labels
    }

    # Save the fitted final model, row-level predictions, and detailed JSON report.
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    prediction_output = test.copy()
    prediction_output["predicted_disease"] = predictions
    prediction_output.to_csv(PREDICTIONS_FILE, index=False)

    report = {
        "model": "LogisticRegression",
        "parameters": model.get_params(),
        "training_rows": int(len(train_validation)),
        "test_rows": int(len(test)),
        "feature_count": len(features),
        "feature_order": features,
        "disease_labels": expected_labels,
        "test_support_by_disease": test_support,
        "diseases_without_test_support": missing_test_labels,
        "metrics": {
            "accuracy": accuracy,
            "macro_f1_all_36_labels_including_zero_support": macro_f1_all_36,
            "macro_f1_supported_34_labels": macro_f1_supported_34,
            "weighted_f1": weighted_f1,
        },
        "classification_report": per_disease_report,
        "input_sha256": {
            "train_csv": checksum(TRAIN_FILE),
            "validation_csv": checksum(VALIDATION_FILE),
            "test_csv": checksum(TEST_FILE),
            "standardized_csv": checksum(STANDARDIZED_FILE),
            "feature_schema": checksum(FEATURE_CONFIG),
            "disease_scope": checksum(DISEASE_CONFIG),
            "split_audit": checksum(SPLIT_AUDIT),
        },
        "test_used_for_final_evaluation": True,
        "test_used_for_tuning": False,
        "training_performed": True,
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("V2 Logistic Regression final test evaluation complete")
    print(f"Train + validation rows: {len(train_validation):,}")
    print(f"Test rows:               {len(test):,}")
    print(f"Accuracy:                {accuracy:.4f}")
    print(f"Macro F1 (supported 34): {macro_f1_supported_34:.4f}")
    print(f"Macro F1 (all 36):       {macro_f1_all_36:.4f}")
    print(f"Weighted F1:             {weighted_f1:.4f}")
    print(f"No test support:         {', '.join(missing_test_labels)}")
    print(f"Model saved to:          {MODEL_FILE}")
    print(f"Report saved to:         {REPORT_FILE}")
    print(f"Predictions saved to:    {PREDICTIONS_FILE}")


if __name__ == "__main__":
    main()

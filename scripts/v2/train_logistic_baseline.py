"""Train the V2 logistic-regression baseline and evaluate on validation only."""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score


# Build paths from this script's location so it can run from any working directory.
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "v2"
FEATURE_CONFIG = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_CONFIG = ROOT / "config" / "v2" / "disease_scope.json"
SPLIT_AUDIT = DATA_DIR / "split_audit.json"
STANDARDIZED_FILE = DATA_DIR / "standardized.csv"
TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
MODEL_FILE = ROOT / "models" / "v2" / "logistic_regression_baseline.pkl"
REPORT_FILE = (
    ROOT
    / "data"
    / "evaluation"
    / "v2"
    / "logistic_regression_baseline_validation.json"
)


def checksum(file_path):
    """Return the SHA-256 checksum of a file for reproducibility metadata."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_partition(frame, name, expected_columns, features, target, expected_labels):
    """Reject malformed input before fitting or scoring the model."""
    if frame.columns.tolist() != expected_columns:
        raise ValueError(f"{name} columns or column order do not match the V2 schema.")
    if frame.empty:
        raise ValueError(f"{name} partition is empty.")
    if frame[target].isna().any():
        raise ValueError(f"{name} contains a missing disease label.")
    if not set(frame[target]).issubset(set(expected_labels)):
        raise ValueError(f"{name} contains a disease label outside the V2 scope.")

    feature_values = frame[features]
    if feature_values.isna().any().any():
        raise ValueError(f"{name} contains missing feature values.")
    if not feature_values.isin([0, 1]).all().all():
        raise ValueError(f"{name} features contain values other than 0 or 1.")


def main():
    # Read the accepted feature schema, disease list, and split audit.
    feature_schema = json.loads(FEATURE_CONFIG.read_text(encoding="utf-8"))
    disease_scope = json.loads(DISEASE_CONFIG.read_text(encoding="utf-8"))
    split_audit = json.loads(SPLIT_AUDIT.read_text(encoding="utf-8"))

    # The feature entries are objects; use their "name" values in schema order.
    target = feature_schema["target_column"]
    features = [feature["name"] for feature in feature_schema["features"]]
    expected_columns = [target, *features]
    expected_labels = [disease["raw_label"] for disease in disease_scope["diseases"]]

    if len(features) != 47:
        raise ValueError(f"Expected 47 features, found {len(features)}.")
    if len(expected_labels) != 36 or len(set(expected_labels)) != 36:
        raise ValueError("The disease scope must contain 36 unique raw labels.")

    # The split audit stores pass/fail checks under "checks" and file hashes at
    # the top level. It does not record separate train/validation file hashes.
    audit_checks = split_audit.get("checks", {})
    if audit_checks.get("saved_vector_groups_do_not_overlap") is not True:
        raise ValueError("The split audit does not confirm that vector groups are isolated.")
    if checksum(STANDARDIZED_FILE) != split_audit.get("standardized_sha256"):
        raise ValueError("The standardized dataset does not match the split audit.")
    if checksum(FEATURE_CONFIG) != split_audit.get("feature_schema_sha256"):
        raise ValueError("The feature schema does not match the split audit.")
    if checksum(DISEASE_CONFIG) != split_audit.get("disease_scope_sha256"):
        raise ValueError("The disease scope does not match the split audit.")

    # Load only train and validation. This script intentionally never reads test.csv.
    train = pd.read_csv(TRAIN_FILE, low_memory=False)
    validation = pd.read_csv(VALIDATION_FILE, low_memory=False)
    validate_partition(
        train, "Training", expected_columns, features, target, expected_labels
    )
    validate_partition(
        validation, "Validation", expected_columns, features, target, expected_labels
    )

    if set(train[target]) != set(expected_labels):
        raise ValueError("The training partition must contain all 36 disease classes.")
    if set(validation[target]) != set(expected_labels):
        raise ValueError("The validation partition must contain all 36 disease classes.")

    # Build hashable feature-vector tuples, excluding disease labels. This confirms
    # the same symptom vector cannot occur in both partitions.
    train_vectors = set(train[features].itertuples(index=False, name=None))
    validation_vectors = set(validation[features].itertuples(index=False, name=None))
    if train_vectors.intersection(validation_vectors):
        raise ValueError("An identical symptom vector appears in train and validation.")

    # Fit a plain, untuned logistic-regression baseline on training rows only.
    model = LogisticRegression(
        C=1.0,
        class_weight=None,
        solver="lbfgs",
        max_iter=5000,
        random_state=42,
    )
    model.fit(train[features], train[target])

    # Evaluate on validation rows only. Keep the held-out test set untouched.
    predictions = model.predict(validation[features])
    metrics = {
        "accuracy": float(accuracy_score(validation[target], predictions)),
        "macro_f1": float(
            f1_score(
                validation[target],
                predictions,
                labels=expected_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                validation[target],
                predictions,
                labels=expected_labels,
                average="weighted",
                zero_division=0,
            )
        ),
    }
    per_disease_report = classification_report(
        validation[target],
        predictions,
        labels=expected_labels,
        output_dict=True,
        zero_division=0,
    )

    # Save the fitted model and the machine-readable validation results separately.
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    report = {
        "model": "LogisticRegression",
        "parameters": model.get_params(),
        "training_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "feature_count": len(features),
        "feature_order": features,
        "disease_labels": expected_labels,
        "metrics": metrics,
        "classification_report": per_disease_report,
        "input_sha256": {
            "train_csv": checksum(TRAIN_FILE),
            "validation_csv": checksum(VALIDATION_FILE),
            "standardized_csv": checksum(STANDARDIZED_FILE),
            "feature_schema": checksum(FEATURE_CONFIG),
            "disease_scope": checksum(DISEASE_CONFIG),
            "split_audit": checksum(SPLIT_AUDIT),
        },
        "test_partition_used": False,
        "training_performed": True,
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("V2 Logistic Regression baseline complete")
    print(f"Training rows:   {len(train):,}")
    print(f"Validation rows: {len(validation):,}")
    print(f"Features:        {len(features)}")
    print(f"Accuracy:        {metrics['accuracy']:.4f}")
    print(f"Macro F1:        {metrics['macro_f1']:.4f}")
    print(f"Weighted F1:     {metrics['weighted_f1']:.4f}")
    print(f"Model saved to:  {MODEL_FILE}")
    print(f"Report saved to: {REPORT_FILE}")
    print("Test partition used: no")


if __name__ == "__main__":
    main()

"""Train a V2 Random Forest baseline and evaluate on validation data only."""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score


# Build all paths from the repository root, based on this script's location.
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "v2"
FEATURE_CONFIG = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_CONFIG = ROOT / "config" / "v2" / "disease_scope.json"
SPLIT_AUDIT = DATA_DIR / "split_audit.json"
STANDARDIZED_FILE = DATA_DIR / "standardized.csv"
TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
MODEL_FILE = ROOT / "models" / "v2" / "random_forest_baseline.pkl"
REPORT_FILE = (
    ROOT
    / "data"
    / "evaluation"
    / "v2"
    / "random_forest_baseline_validation.json"
)


def checksum(file_path):
    """Return a file's SHA-256 checksum for the reproducibility report."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    feature_schema = json.loads(FEATURE_CONFIG.read_text(encoding="utf-8"))
    disease_scope = json.loads(DISEASE_CONFIG.read_text(encoding="utf-8"))
    split_audit = json.loads(SPLIT_AUDIT.read_text(encoding="utf-8"))

    # Use the accepted feature order and exact raw disease labels from config.
    target = feature_schema["target_column"]
    features = [feature["name"] for feature in feature_schema["features"]]
    expected_columns = [target, *features]
    expected_labels = [disease["raw_label"] for disease in disease_scope["diseases"]]

    if len(features) != 47:
        raise ValueError(f"Expected 47 features, found {len(features)}.")
    if len(expected_labels) != 36 or len(set(expected_labels)) != 36:
        raise ValueError("The disease scope must contain 36 unique raw labels.")

    # Confirm that this is the audited data contract and group-isolated split.
    audit_checks = split_audit.get("checks", {})
    if audit_checks.get("saved_vector_groups_do_not_overlap") is not True:
        raise ValueError("The split audit does not confirm vector-group isolation.")
    if checksum(STANDARDIZED_FILE) != split_audit.get("standardized_sha256"):
        raise ValueError("standardized.csv checksum does not match the split audit.")
    if checksum(FEATURE_CONFIG) != split_audit.get("feature_schema_sha256"):
        raise ValueError("Feature schema checksum does not match the split audit.")
    if checksum(DISEASE_CONFIG) != split_audit.get("disease_scope_sha256"):
        raise ValueError("Disease scope checksum does not match the split audit.")

    # Load only training and validation data. The test partition is not opened.
    train = pd.read_csv(TRAIN_FILE, low_memory=False)
    validation = pd.read_csv(VALIDATION_FILE, low_memory=False)

    for name, frame in (("Training", train), ("Validation", validation)):
        if frame.columns.tolist() != expected_columns:
            raise ValueError(f"{name} columns/order do not match the V2 schema.")
        if frame.empty:
            raise ValueError(f"{name} partition is empty.")
        if frame[target].isna().any():
            raise ValueError(f"{name} partition contains missing disease labels.")
        if not set(frame[target]).issubset(set(expected_labels)):
            raise ValueError(f"{name} partition contains labels outside the V2 scope.")
        if frame[features].isna().any().any():
            raise ValueError(f"{name} partition contains missing feature values.")
        if not frame[features].isin([0, 1]).all().all():
            raise ValueError(f"{name} features contain values other than 0 or 1.")
        if set(frame[target]) != set(expected_labels):
            raise ValueError(f"{name} partition does not contain all 36 diseases.")

    # Group identity uses the 47 feature values only, never the target label.
    train_vectors = set(train[features].itertuples(index=False, name=None))
    validation_vectors = set(validation[features].itertuples(index=False, name=None))
    if train_vectors.intersection(validation_vectors):
        raise ValueError("An identical symptom vector appears in train and validation.")

    # This baseline uses fixed settings and learns from training rows only.
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight=None,
    )
    model.fit(train[features], train[target])

    # Validation measures this baseline; it does not participate in model fitting.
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

    # Save the model and its validation report in V2-specific locations.
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    report = {
        "model": "RandomForestClassifier",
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

    print("V2 Random Forest baseline complete")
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

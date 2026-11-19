"""Exploratory comparison of V2 model candidates on the already-used test split.

Because results are compared across candidates here, this test set is no longer
an independent final benchmark for selecting a winner.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "v2"
FEATURE_CONFIG = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_CONFIG = ROOT / "config" / "v2" / "disease_scope.json"
SPLIT_AUDIT = DATA_DIR / "split_audit.json"
STANDARDIZED_FILE = DATA_DIR / "standardized.csv"
TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
TEST_FILE = DATA_DIR / "test.csv"
REPORT_FILE = ROOT / "data" / "evaluation" / "v2" / "exploratory_test_model_comparison.json"


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(frame, name, columns, features, target, labels):
    if frame.empty or frame.columns.tolist() != columns:
        raise ValueError(f"{name} is empty or its columns do not match the schema.")
    if frame[target].isna().any() or not set(frame[target]).issubset(set(labels)):
        raise ValueError(f"{name} contains missing or out-of-scope disease labels.")
    if frame[features].isna().any().any() or not frame[features].isin([0, 1]).all().all():
        raise ValueError(f"{name} contains missing or non-binary features.")


def main():
    feature_schema = json.loads(FEATURE_CONFIG.read_text(encoding="utf-8"))
    disease_scope = json.loads(DISEASE_CONFIG.read_text(encoding="utf-8"))
    audit = json.loads(SPLIT_AUDIT.read_text(encoding="utf-8"))
    target = feature_schema["target_column"]
    features = [feature["name"] for feature in feature_schema["features"]]
    labels = [disease["raw_label"] for disease in disease_scope["diseases"]]
    columns = [target, *features]

    if len(features) != 47 or len(set(features)) != 47:
        raise ValueError("Expected 47 unique V2 features.")
    if len(labels) != 36 or len(set(labels)) != 36:
        raise ValueError("Expected 36 unique V2 disease labels.")
    checks = audit.get("checks", {})
    if checks.get("saved_vector_groups_do_not_overlap") is not True:
        raise ValueError("Split audit does not confirm symptom-vector isolation.")
    for path, audit_key in (
        (STANDARDIZED_FILE, "standardized_sha256"),
        (FEATURE_CONFIG, "feature_schema_sha256"),
        (DISEASE_CONFIG, "disease_scope_sha256"),
    ):
        if checksum(path) != audit.get(audit_key):
            raise ValueError(f"Audit checksum mismatch: {path.name}")

    train = pd.read_csv(TRAIN_FILE, low_memory=False)
    validation = pd.read_csv(VALIDATION_FILE, low_memory=False)
    test = pd.read_csv(TEST_FILE, low_memory=False)
    for name, frame in (("Train", train), ("Validation", validation), ("Test", test)):
        validate(frame, name, columns, features, target, labels)
    if set(train[target]) != set(labels) or set(validation[target]) != set(labels):
        raise ValueError("Train and validation must each contain all 36 diseases.")

    # Refit each fixed candidate on the same development rows for an apples-to-apples
    # exploratory comparison. The test split is used only for scoring in this script.
    development = pd.concat([train, validation], ignore_index=True)
    x_train = development[features]
    y_train = development[target]
    x_test = test[features]
    y_test = test[target]
    supported_labels = [label for label in labels if label in set(y_test)]

    candidates = {
        "Logistic Regression (selected tuned settings; reference)": LogisticRegression(
            C=1.0, class_weight=None, solver="lbfgs", max_iter=5000, random_state=42
        ),
        "Random Forest (baseline)": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1, class_weight=None
        ),
        "Random Forest (tuned)": RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            max_features="sqrt",
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "KNN (default baseline)": KNeighborsClassifier(algorithm="brute", n_jobs=-1),
        "KNN (tuned)": KNeighborsClassifier(
            n_neighbors=15,
            weights="distance",
            metric="jaccard",
            algorithm="brute",
            n_jobs=-1,
        ),
    }

    results = []
    for name, model in candidates.items():
        print(f"Fitting and evaluating: {name}", flush=True)
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        scores = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "macro_f1_supported_test_classes": float(
                f1_score(y_test, predictions, labels=supported_labels, average="macro", zero_division=0)
            ),
            "macro_f1_all_36_labels": float(
                f1_score(y_test, predictions, labels=labels, average="macro", zero_division=0)
            ),
            "weighted_f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        }
        results.append(
            {
                "model": name,
                "parameters": model.get_params(),
                "metrics": scores,
                "classification_report": classification_report(
                    y_test, predictions, labels=labels, output_dict=True, zero_division=0
                ),
            }
        )
        print(
            f"  accuracy={scores['accuracy']:.4f}, "
            f"macro_f1_34={scores['macro_f1_supported_test_classes']:.4f}, "
            f"macro_f1_36={scores['macro_f1_all_36_labels']:.4f}, "
            f"weighted_f1={scores['weighted_f1']:.4f}",
            flush=True,
        )

    results.sort(key=lambda result: result["metrics"]["macro_f1_supported_test_classes"], reverse=True)
    missing_test_labels = sorted(set(labels) - set(y_test))
    report = {
        "purpose": "Exploratory comparison after test-set evaluation; not an independent final benchmark.",
        "selection_warning": "Comparing candidates on test makes it part of model selection. Do not report the top score as an unbiased final estimate.",
        "training_rows": int(len(development)),
        "test_rows": int(len(test)),
        "features": features,
        "disease_labels": labels,
        "test_labels_without_support": missing_test_labels,
        "ranking_metric": "macro_f1_supported_test_classes",
        "ranking": [
            {"rank": rank, "model": item["model"], **item["metrics"]}
            for rank, item in enumerate(results, start=1)
        ],
        "candidate_details": results,
        "input_sha256": {
            "train_csv": checksum(TRAIN_FILE),
            "validation_csv": checksum(VALIDATION_FILE),
            "test_csv": checksum(TEST_FILE),
            "standardized_csv": checksum(STANDARDIZED_FILE),
            "feature_schema": checksum(FEATURE_CONFIG),
            "disease_scope": checksum(DISEASE_CONFIG),
            "split_audit": checksum(SPLIT_AUDIT),
        },
    }
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\nExploratory ranking by test macro F1 across supported classes:")
    for row in report["ranking"]:
        print(f"{row['rank']}. {row['model']}: {row['macro_f1_supported_test_classes']:.4f}")
    print(f"Report saved to: {REPORT_FILE}")
    print("This test-based ranking is exploratory and must not be treated as an independent final estimate.")


if __name__ == "__main__":
    main()

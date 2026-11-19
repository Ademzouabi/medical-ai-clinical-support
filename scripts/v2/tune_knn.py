"""Tune a V2 KNN model with grouped CV and evaluate on validation only."""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "v2"
FEATURE_CONFIG = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_CONFIG = ROOT / "config" / "v2" / "disease_scope.json"
SPLIT_AUDIT = DATA_DIR / "split_audit.json"
STANDARDIZED_FILE = DATA_DIR / "standardized.csv"
TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
MODEL_FILE = ROOT / "models" / "v2" / "knn_tuned.pkl"
REPORT_FILE = ROOT / "data" / "evaluation" / "v2" / "knn_tuned_validation.json"
EVALUATION_DIR = ROOT / "data" / "evaluation" / "v2"


def checksum(file_path):
    """Return a file's SHA-256 checksum for the experiment report."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_partition(frame, name, expected_columns, features, target, labels):
    """Check partition shape, labels, and binary feature values."""
    if frame.columns.tolist() != expected_columns:
        raise ValueError(f"{name} columns/order do not match the V2 feature schema.")
    if frame.empty:
        raise ValueError(f"{name} partition is empty.")
    if frame[target].isna().any() or set(frame[target]) != set(labels):
        raise ValueError(f"{name} must contain all 36 valid disease labels.")
    if frame[features].isna().any().any():
        raise ValueError(f"{name} contains missing feature values.")
    if not frame[features].isin([0, 1]).all().all():
        raise ValueError(f"{name} features must all be binary (0 or 1).")


def load_model_metrics(filename):
    """Read validation metrics from an earlier saved model report."""
    path = EVALUATION_DIR / filename
    if not path.exists():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    return report.get("metrics", report.get("validation_metrics"))


def main():
    feature_schema = json.loads(FEATURE_CONFIG.read_text(encoding="utf-8"))
    disease_scope = json.loads(DISEASE_CONFIG.read_text(encoding="utf-8"))
    split_audit = json.loads(SPLIT_AUDIT.read_text(encoding="utf-8"))

    target = feature_schema["target_column"]
    features = [item["name"] for item in feature_schema["features"]]
    expected_columns = [target, *features]
    expected_labels = [item["raw_label"] for item in disease_scope["diseases"]]

    if len(features) != 47:
        raise ValueError(f"Expected 47 features, found {len(features)}.")
    if len(expected_labels) != 36 or len(set(expected_labels)) != 36:
        raise ValueError("Disease scope must contain 36 unique raw labels.")

    # Verify the audited data/configs and saved group-isolation check.
    audit_checks = split_audit.get("checks", {})
    if audit_checks.get("saved_vector_groups_do_not_overlap") is not True:
        raise ValueError("Split audit does not confirm vector-group isolation.")
    if checksum(STANDARDIZED_FILE) != split_audit.get("standardized_sha256"):
        raise ValueError("standardized.csv checksum does not match the split audit.")
    if checksum(FEATURE_CONFIG) != split_audit.get("feature_schema_sha256"):
        raise ValueError("Feature schema checksum does not match the split audit.")
    if checksum(DISEASE_CONFIG) != split_audit.get("disease_scope_sha256"):
        raise ValueError("Disease scope checksum does not match the split audit.")

    # Only train and validation are loaded. The held-out test file is never read.
    train = pd.read_csv(TRAIN_FILE, low_memory=False)
    validation = pd.read_csv(VALIDATION_FILE, low_memory=False)
    validate_partition(train, "Training", expected_columns, features, target, expected_labels)
    validate_partition(
        validation, "Validation", expected_columns, features, target, expected_labels
    )

    # Group by exact symptom vector only; disease labels do not define identity.
    train_vectors = set(train[features].itertuples(index=False, name=None))
    validation_vectors = set(validation[features].itertuples(index=False, name=None))
    if train_vectors.intersection(validation_vectors):
        raise ValueError("An identical symptom vector crosses train and validation.")
    groups = pd.MultiIndex.from_frame(train[features]).factorize(sort=False)[0]
    if len(set(groups)) < 3:
        raise ValueError("At least three distinct training vectors are required.")

    # Select KNN settings by macro F1 using group-isolated folds inside training data.
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    scorer = make_scorer(
        f1_score,
        labels=expected_labels,
        average="macro",
        zero_division=0,
    )
    parameter_grid = {
        "n_neighbors": [3, 5, 9, 15],
        "weights": ["uniform", "distance"],
        "metric": ["hamming", "jaccard"],
    }
    base_model = KNeighborsClassifier(
        algorithm="brute",
        n_jobs=-1,
    )
    search = GridSearchCV(
        estimator=base_model,
        param_grid=parameter_grid,
        scoring=scorer,
        cv=cv,
        refit=True,
        n_jobs=1,
        verbose=1,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(train[features], train[target], groups=groups)

    # GridSearchCV refits the winner on all training rows; validation is scored once.
    best_model = search.best_estimator_
    predictions = best_model.predict(validation[features])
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

    candidate_results = []
    for index, params in enumerate(search.cv_results_["params"]):
        candidate_results.append(
            {
                "rank": int(search.cv_results_["rank_test_score"][index]),
                "mean_macro_f1": float(search.cv_results_["mean_test_score"][index]),
                "std_macro_f1": float(search.cv_results_["std_test_score"][index]),
                "parameters": params,
            }
        )
    candidate_results.sort(key=lambda result: result["rank"])

    model_metrics = {
        "Logistic Regression baseline": load_model_metrics(
            "logistic_regression_baseline_validation.json"
        ),
        "Logistic Regression tuned": load_model_metrics(
            "logistic_regression_tuned_validation.json"
        ),
        "Random Forest baseline": load_model_metrics(
            "random_forest_baseline_validation.json"
        ),
        "Random Forest tuned": load_model_metrics(
            "random_forest_tuned_validation.json"
        ),
        "KNN tuned": metrics,
    }
    ranking = [
        {"model": name, **scores}
        for name, scores in model_metrics.items()
        if scores is not None
    ]
    ranking.sort(key=lambda row: row["macro_f1"], reverse=True)
    for position, row in enumerate(ranking, start=1):
        row["rank_by_macro_f1"] = position

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_FILE)

    report = {
        "model": "KNeighborsClassifier",
        "selection_method": "3-fold StratifiedGroupKFold on training partition",
        "selection_metric": "macro_f1 across the 36 accepted disease labels",
        "cross_validation_folds": 3,
        "cross_validation_group_count": int(len(set(groups))),
        "best_cross_validation_macro_f1": float(search.best_score_),
        "best_parameters": search.best_params_,
        "candidate_results": candidate_results,
        "training_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "feature_count": len(features),
        "feature_order": features,
        "disease_labels": expected_labels,
        "validation_metrics": metrics,
        "validation_classification_report": per_disease_report,
        "validation_model_ranking_by_macro_f1": ranking,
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

    print("V2 KNN tuning complete")
    print(f"Candidates evaluated: {len(candidate_results)}")
    print(f"Best CV macro F1:     {search.best_score_:.4f}")
    print(f"Best parameters:      {search.best_params_}")
    print(f"Validation accuracy:  {metrics['accuracy']:.4f}")
    print(f"Validation macro F1:  {metrics['macro_f1']:.4f}")
    print(f"Validation weighted F1: {metrics['weighted_f1']:.4f}")
    print("Validation ranking by macro F1:")
    for row in ranking:
        print(
            f"  {row['rank_by_macro_f1']}. {row['model']}: "
            f"macro F1={row['macro_f1']:.4f}, "
            f"accuracy={row['accuracy']:.4f}, weighted F1={row['weighted_f1']:.4f}"
        )
    print(f"Model saved to:  {MODEL_FILE}")
    print(f"Report saved to: {REPORT_FILE}")
    print("Test partition used: no")


if __name__ == "__main__":
    main()

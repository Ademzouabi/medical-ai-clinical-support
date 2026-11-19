"""Tune an approximate RBF-kernel SVM with grouped CV; evaluate validation only."""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import accuracy_score, classification_report, f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "v2"
FEATURE_CONFIG = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_CONFIG = ROOT / "config" / "v2" / "disease_scope.json"
SPLIT_AUDIT = DATA_DIR / "split_audit.json"
STANDARDIZED_FILE = DATA_DIR / "standardized.csv"
TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
MODEL_FILE = ROOT / "models" / "v2" / "rbf_svm_approx_tuned.pkl"
REPORT_FILE = ROOT / "data" / "evaluation" / "v2" / "rbf_svm_approx_tuned_validation.json"


def checksum(path):
    """Return a SHA-256 checksum for reproducibility metadata."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_partition(frame, name, expected_columns, features, target, labels):
    """Check the schema, allowed labels, and binary input values."""
    if frame.columns.tolist() != expected_columns:
        raise ValueError(f"{name} columns/order do not match the V2 schema.")
    if frame.empty:
        raise ValueError(f"{name} partition is empty.")
    if frame[target].isna().any() or set(frame[target]) != set(labels):
        raise ValueError(f"{name} must contain all 36 accepted disease labels.")
    if frame[features].isna().any().any():
        raise ValueError(f"{name} contains missing features.")
    if not frame[features].isin([0, 1]).all().all():
        raise ValueError(f"{name} features must be binary (0 or 1).")


def main():
    # Read the fixed V2 input order, disease labels, and audited split metadata.
    feature_schema = json.loads(FEATURE_CONFIG.read_text(encoding="utf-8"))
    disease_scope = json.loads(DISEASE_CONFIG.read_text(encoding="utf-8"))
    split_audit = json.loads(SPLIT_AUDIT.read_text(encoding="utf-8"))
    target = feature_schema["target_column"]
    features = [item["name"] for item in feature_schema["features"]]
    labels = [item["raw_label"] for item in disease_scope["diseases"]]
    expected_columns = [target, *features]

    if len(features) != 47 or len(set(features)) != 47:
        raise ValueError("Expected 47 unique V2 features.")
    if len(labels) != 36 or len(set(labels)) != 36:
        raise ValueError("Expected 36 unique V2 disease labels.")

    # Verify the exact data/configuration hashes and the split's group-isolation check.
    audit_checks = split_audit.get("checks", {})
    if audit_checks.get("saved_vector_groups_do_not_overlap") is not True:
        raise ValueError("Split audit does not confirm symptom-vector isolation.")
    for path, audit_key in (
        (STANDARDIZED_FILE, "standardized_sha256"),
        (FEATURE_CONFIG, "feature_schema_sha256"),
        (DISEASE_CONFIG, "disease_scope_sha256"),
    ):
        if checksum(path) != split_audit.get(audit_key):
            raise ValueError(f"Split-audit checksum mismatch for {path.name}.")

    # Do not load test.csv in this experiment. It stays out of both tuning and scoring.
    train = pd.read_csv(TRAIN_FILE, low_memory=False)
    validation = pd.read_csv(VALIDATION_FILE, low_memory=False)
    validate_partition(train, "Training", expected_columns, features, target, labels)
    validate_partition(
        validation, "Validation", expected_columns, features, target, labels
    )

    # Group only by the 47 symptom values: identical vectors stay in one CV fold,
    # even if the raw dataset has conflicting disease labels for that vector.
    train_vectors = set(train[features].itertuples(index=False, name=None))
    validation_vectors = set(validation[features].itertuples(index=False, name=None))
    if train_vectors & validation_vectors:
        raise ValueError("An identical symptom vector crosses train and validation.")
    groups = pd.MultiIndex.from_frame(train[features]).factorize(sort=False)[0]
    if len(set(groups)) < 3:
        raise ValueError("At least three distinct training vectors are required.")

    # Nystroem approximates the RBF kernel with 300 basis samples. This makes the
    # nonlinear SVM practical here compared with fitting an exact kernel SVC.
    pipeline = Pipeline(
        [
            (
                "rbf_map",
                Nystroem(kernel="rbf", n_components=300, random_state=42),
            ),
            (
                "svm",
                LinearSVC(dual="auto", max_iter=10000, random_state=42),
            ),
        ]
    )
    parameter_grid = {
        "rbf_map__gamma": [0.02, 0.1],
        "svm__C": [0.1, 1.0, 10.0],
        "svm__class_weight": [None, "balanced"],
    }
    scorer = make_scorer(
        f1_score, labels=labels, average="macro", zero_division=0
    )
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring=scorer,
        cv=cv,
        refit=True,
        n_jobs=1,
        verbose=2,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(train[features], train[target], groups=groups)

    # The selected pipeline is fit on all train rows, then scored once on validation.
    best_model = search.best_estimator_
    predictions = best_model.predict(validation[features])
    metrics = {
        "accuracy": float(accuracy_score(validation[target], predictions)),
        "macro_f1": float(
            f1_score(
                validation[target], predictions, labels=labels,
                average="macro", zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                validation[target], predictions, labels=labels,
                average="weighted", zero_division=0,
            )
        ),
    }
    per_disease_report = classification_report(
        validation[target], predictions, labels=labels,
        output_dict=True, zero_division=0,
    )
    candidate_results = [
        {
            "rank": int(search.cv_results_["rank_test_score"][i]),
            "mean_macro_f1": float(search.cv_results_["mean_test_score"][i]),
            "std_macro_f1": float(search.cv_results_["std_test_score"][i]),
            "parameters": parameters,
        }
        for i, parameters in enumerate(search.cv_results_["params"])
    ]
    candidate_results.sort(key=lambda result: result["rank"])

    # Preserve the selected pipeline and a report of the data, settings, and scores.
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_FILE)
    report = {
        "model": "Nystroem RBF kernel approximation + LinearSVC",
        "kernel_approximation_components": 300,
        "selection_method": "3-fold StratifiedGroupKFold on train partition",
        "selection_metric": "macro F1 across all 36 V2 disease labels",
        "cross_validation_folds": 3,
        "cross_validation_group_count": int(len(set(groups))),
        "best_cross_validation_macro_f1": float(search.best_score_),
        "best_parameters": search.best_params_,
        "candidate_results": candidate_results,
        "training_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "feature_count": len(features),
        "feature_order": features,
        "disease_labels": labels,
        "validation_metrics": metrics,
        "validation_classification_report": per_disease_report,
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

    print("V2 approximate RBF SVM experiment complete")
    print(f"Candidates evaluated: {len(candidate_results)}")
    print(f"Best grouped-CV macro F1: {search.best_score_:.4f}")
    print(f"Best parameters:          {search.best_params_}")
    print(f"Validation accuracy:      {metrics['accuracy']:.4f}")
    print(f"Validation macro F1:      {metrics['macro_f1']:.4f}")
    print(f"Validation weighted F1:   {metrics['weighted_f1']:.4f}")
    print(f"Model saved to:           {MODEL_FILE}")
    print(f"Report saved to:          {REPORT_FILE}")
    print("Test partition used: no")


if __name__ == "__main__":
    main()


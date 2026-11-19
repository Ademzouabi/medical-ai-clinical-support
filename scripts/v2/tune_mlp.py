"""Tune a small V2 multilayer perceptron using grouped CV and validation data."""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier


# Paths are based on this script so it works from any current directory.
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "v2"
FEATURE_SCHEMA_PATH = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_SCOPE_PATH = ROOT / "config" / "v2" / "disease_scope.json"
SPLIT_AUDIT_PATH = DATA_DIR / "split_audit.json"
STANDARDIZED_CSV_PATH = DATA_DIR / "standardized.csv"
TRAIN_CSV_PATH = DATA_DIR / "train.csv"
VALIDATION_CSV_PATH = DATA_DIR / "validation.csv"
MODEL_PATH = ROOT / "models" / "v2" / "mlp_tuned.pkl"
REPORT_PATH = ROOT / "data" / "evaluation" / "v2" / "mlp_tuned_validation.json"


def checksum(file_path: Path) -> str:
    """Return a file's SHA-256 digest for reproducibility metadata."""
    digest = hashlib.sha256()
    with file_path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_partition(frame, name, expected_columns, features, target, labels):
    """Reject malformed or out-of-scope data before fitting or scoring."""
    if frame.columns.tolist() != expected_columns:
        raise ValueError(f"{name} columns/order do not match the V2 feature schema.")
    if frame.empty:
        raise ValueError(f"{name} partition is empty.")
    if frame[target].isna().any() or not set(frame[target]).issubset(set(labels)):
        raise ValueError(f"{name} contains missing or out-of-scope disease labels.")
    if frame[features].isna().any().any():
        raise ValueError(f"{name} contains missing feature values.")
    if not frame[features].isin([0, 1]).all().all():
        raise ValueError(f"{name} features must all be binary (0 or 1).")


def main():
    # Load the accepted feature/disease contract and the split provenance record.
    feature_schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    disease_scope = json.loads(DISEASE_SCOPE_PATH.read_text(encoding="utf-8"))
    split_audit = json.loads(SPLIT_AUDIT_PATH.read_text(encoding="utf-8"))

    target = feature_schema["target_column"]
    features = [entry["name"] for entry in feature_schema["features"]]
    expected_columns = [target, *features]
    labels = [entry["raw_label"] for entry in disease_scope["diseases"]]
    if len(features) != 47 or len(set(features)) != 47:
        raise ValueError("Expected exactly 47 unique V2 features.")
    if len(labels) != 36 or len(set(labels)) != 36:
        raise ValueError("Expected exactly 36 unique V2 disease labels.")

    # Refuse to use partitions if their source data/configuration changed after audit.
    audit_checks = split_audit.get("checks", {})
    if audit_checks.get("saved_vector_groups_do_not_overlap") is not True:
        raise ValueError("Split audit does not confirm symptom-vector isolation.")
    expected_hashes = {
        STANDARDIZED_CSV_PATH: split_audit.get("standardized_sha256"),
        FEATURE_SCHEMA_PATH: split_audit.get("feature_schema_sha256"),
        DISEASE_SCOPE_PATH: split_audit.get("disease_scope_sha256"),
    }
    for path, expected_hash in expected_hashes.items():
        if not expected_hash or checksum(path) != expected_hash:
            raise ValueError(f"{path.name} checksum does not match the split audit.")

    # Only training and validation are read. The held-out test file is not used.
    train = pd.read_csv(TRAIN_CSV_PATH, low_memory=False)
    validation = pd.read_csv(VALIDATION_CSV_PATH, low_memory=False)
    validate_partition(train, "Training", expected_columns, features, target, labels)
    validate_partition(
        validation, "Validation", expected_columns, features, target, labels
    )
    if set(train[target]) != set(labels) or set(validation[target]) != set(labels):
        raise ValueError("Train and validation must each contain all 36 diseases.")

    # Group by feature vectors alone, so conflicting labels for one vector stay together.
    train_vectors = set(train[features].itertuples(index=False, name=None))
    validation_vectors = set(validation[features].itertuples(index=False, name=None))
    if train_vectors.intersection(validation_vectors):
        raise ValueError("An identical symptom vector crosses train and validation.")
    groups = pd.MultiIndex.from_frame(train[features]).factorize(sort=False)[0]
    group_count = len(set(groups))
    if group_count < 3:
        raise ValueError("At least three distinct training symptom vectors are required.")

    # Compare a small, deliberate set of configurations around the previous winner.
    # It varies activation, network size/depth, L2 strength, and learning rate.
    # Adam's default batch size is 200 for this dataset, so keep it fixed here.
    # Built-in early stopping stays off because its internal holdout is not grouped
    # by symptom vector.
    base_model = MLPClassifier(
        solver="adam",
        max_iter=500,
        random_state=42,
        early_stopping=False,
    )
    parameter_grid = [
        # Previous winner from the first MLP run; this is the reference candidate.
        {"activation": ["relu"], "hidden_layer_sizes": [(64,)], "alpha": [0.01], "learning_rate_init": [0.001]},
        # Change one major choice at a time to make the comparison interpretable.
        {"activation": ["relu"], "hidden_layer_sizes": [(32,)], "alpha": [0.01], "learning_rate_init": [0.001]},
        {"activation": ["relu"], "hidden_layer_sizes": [(128,)], "alpha": [0.01], "learning_rate_init": [0.001]},
        {"activation": ["relu"], "hidden_layer_sizes": [(64, 32)], "alpha": [0.01], "learning_rate_init": [0.001]},
        {"activation": ["tanh"], "hidden_layer_sizes": [(64,)], "alpha": [0.01], "learning_rate_init": [0.001]},
        {"activation": ["relu"], "hidden_layer_sizes": [(64,)], "alpha": [0.001], "learning_rate_init": [0.001]},
        {"activation": ["relu"], "hidden_layer_sizes": [(64,)], "alpha": [0.1], "learning_rate_init": [0.001]},
        {"activation": ["relu"], "hidden_layer_sizes": [(64,)], "alpha": [0.01], "learning_rate_init": [0.0003]},
        {"activation": ["relu"], "hidden_layer_sizes": [(64,)], "alpha": [0.01], "learning_rate_init": [0.003]},
    ]
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    scorer = make_scorer(
        f1_score, labels=labels, average="macro", zero_division=0
    )
    search = GridSearchCV(
        estimator=base_model,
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

    # GridSearchCV refits its winner on all training rows; validation is scored once.
    best_model = search.best_estimator_
    predictions = best_model.predict(validation[features])
    metrics = {
        "accuracy": float(accuracy_score(validation[target], predictions)),
        "macro_f1": float(
            f1_score(
                validation[target], predictions,
                labels=labels, average="macro", zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                validation[target], predictions,
                labels=labels, average="weighted", zero_division=0,
            )
        ),
    }
    per_disease = classification_report(
        validation[target], predictions, labels=labels,
        output_dict=True, zero_division=0,
    )

    # Keep each candidate's fold scores as well as its mean and spread.
    candidate_results = []
    for index, parameters in enumerate(search.cv_results_["params"]):
        candidate_results.append(
            {
                "rank": int(search.cv_results_["rank_test_score"][index]),
                "parameters": parameters,
                "fold_macro_f1": [
                    float(search.cv_results_[f"split{fold}_test_score"][index])
                    for fold in range(3)
                ],
                "mean_macro_f1": float(search.cv_results_["mean_test_score"][index]),
                "std_macro_f1": float(search.cv_results_["std_test_score"][index]),
            }
        )
    candidate_results.sort(key=lambda result: result["rank"])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    report = {
        "model": "MLPClassifier",
        "selection_method": (
            "3-fold StratifiedGroupKFold on training partition; "
            "nine prespecified candidates including the previous winner"
        ),
        "selection_metric": "macro F1 across the 36 accepted disease labels",
        "cross_validation_folds": 3,
        "candidate_count": len(candidate_results),
        "tuned_parameters": [
            "activation", "hidden_layer_sizes", "alpha", "learning_rate_init"
        ],
        "cross_validation_group_count": int(group_count),
        "best_cross_validation_macro_f1": float(search.best_score_),
        "best_parameters": search.best_params_,
        "candidate_results": candidate_results,
        "best_model_training_iterations": int(best_model.n_iter_),
        "max_iter": int(best_model.max_iter),
        "best_model_reached_max_iter": bool(best_model.n_iter_ >= best_model.max_iter),
        "training_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "feature_count": len(features),
        "feature_order": features,
        "disease_labels": labels,
        "validation_metrics": metrics,
        "validation_classification_report": per_disease,
        "input_sha256": {
            "train_csv": checksum(TRAIN_CSV_PATH),
            "validation_csv": checksum(VALIDATION_CSV_PATH),
            "standardized_csv": checksum(STANDARDIZED_CSV_PATH),
            "feature_schema": checksum(FEATURE_SCHEMA_PATH),
            "disease_scope": checksum(DISEASE_SCOPE_PATH),
            "split_audit": checksum(SPLIT_AUDIT_PATH),
        },
        "test_partition_used": False,
        "training_performed": True,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("V2 MLP tuning complete")
    print(f"Candidates evaluated: {len(candidate_results)}")
    print(f"Best CV macro F1:     {search.best_score_:.4f}")
    print(f"Best parameters:      {search.best_params_}")
    print(f"Best model iterations: {best_model.n_iter_}/{best_model.max_iter}")
    print(f"Validation accuracy:  {metrics['accuracy']:.4f}")
    print(f"Validation macro F1:  {metrics['macro_f1']:.4f}")
    print(f"Validation weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"Model saved to:       {MODEL_PATH}")
    print(f"Report saved to:      {REPORT_PATH}")
    print("Test partition used: no")


if __name__ == "__main__":
    main()

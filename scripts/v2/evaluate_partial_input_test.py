"""Exploratory held-out evaluation for simulated partial symptom reports.

Candidate settings are frozen from the training/validation comparison:
Bernoulli alpha=1, class-specific TAN alpha=1, and masked-input logistic C=0.1.
This script does not tune parameters on test.csv and never saves a fitted model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.v2.evaluate_partial_bayes_enhancements import (  # noqa: E402
    CAPS,
    REPEATS,
    SEED,
    bernoulli_probabilities,
    fit_tan,
    make_masked_training_set,
    make_scenarios,
    score_bernoulli,
    score_tan,
    summarize_predictions,
)


DATA_DIR = ROOT / "data" / "processed" / "v2"
FEATURE_CONFIG = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_CONFIG = ROOT / "config" / "v2" / "disease_scope.json"
SPLIT_AUDIT = DATA_DIR / "split_audit.json"
TRAIN_FILE = DATA_DIR / "train.csv"
TEST_FILE = DATA_DIR / "test.csv"
REPORT_FILE = ROOT / "data" / "evaluation" / "v2" / "partial_input_test_exploratory.json"


def validate_partition(frame: pd.DataFrame, name: str, target: str,
                       features: list[str], labels: list[str],
                       require_all_labels: bool) -> None:
    expected_columns = [target, *features]
    if frame.columns.tolist() != expected_columns:
        raise ValueError(f"{name}.csv columns/order do not match the V2 schema.")
    if frame.empty or frame.isna().any().any():
        raise ValueError(f"{name}.csv is empty or contains missing values.")
    found_labels = set(frame[target].unique())
    if not found_labels.issubset(set(labels)):
        raise ValueError(f"{name}.csv contains labels outside the approved 36-class scope.")
    if require_all_labels and found_labels != set(labels):
        raise ValueError(f"{name}.csv must contain all 36 approved labels.")
    if not frame[features].isin([0, 1]).all().all():
        raise ValueError(f"{name}.csv contains non-binary feature values.")


def main() -> None:
    feature_config = json.loads(FEATURE_CONFIG.read_text(encoding="utf-8"))
    disease_config = json.loads(DISEASE_CONFIG.read_text(encoding="utf-8"))
    split_audit = json.loads(SPLIT_AUDIT.read_text(encoding="utf-8"))
    target = feature_config["target_column"]
    features = [item["name"] for item in feature_config["features"]]
    labels = [item["raw_label"] for item in disease_config["diseases"]]

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)
    validate_partition(train, "train", target, features, labels, require_all_labels=True)
    validate_partition(test, "test", target, features, labels, require_all_labels=False)

    # The audit confirms the already-created split keeps exact feature vectors
    # together. Verify that property directly for train and test as well.
    audit = split_audit.get("checks", {})
    if audit.get("saved_vector_groups_do_not_overlap") is not True:
        raise ValueError("The split audit does not confirm exact-vector group isolation.")
    train_vectors = set(train[features].itertuples(index=False, name=None))
    test_vectors = set(test[features].itertuples(index=False, name=None))
    if train_vectors.intersection(test_vectors):
        raise ValueError("An exact symptom vector crosses train and test.")
    audited_test_rows = split_audit.get("partitions", {}).get("test", {}).get("row_count")
    if audited_test_rows != len(test):
        raise ValueError("test.csv row count differs from the saved split audit.")

    train_x = train[features].to_numpy(dtype=np.int8)
    train_y = train[target].to_numpy()
    test_positive_count = test[features].sum(axis=1).to_numpy()
    positive_test = test.loc[test_positive_count > 0].reset_index(drop=True)
    no_positive_rows = int((test_positive_count == 0).sum())

    # Scenarios are generated once and shared by all fixed candidates.
    scenarios = {
        cap: make_scenarios(
            positive_test, target, features, cap, REPEATS, SEED + cap
        )
        for cap in CAPS
    }

    # Fit candidates using train.csv only; settings were selected on validation.
    priors, conditional = bernoulli_probabilities(train_x, train_y, labels, alpha=1.0)
    tan_models = fit_tan(train_x, train_y, labels, alpha=1.0)
    masked_train_x, masked_train_y = make_masked_training_set(train_x, train_y, CAPS, SEED)
    masked_logistic = LogisticRegression(
        C=0.1, solver="lbfgs", max_iter=1000, tol=1e-4, random_state=SEED
    )
    masked_logistic.fit(masked_train_x, masked_train_y)
    label_to_index = {label: index for index, label in enumerate(labels)}

    results_by_candidate: dict[str, dict[str, object]] = {
        "bernoulli_naive_bayes_alpha_1": {},
        "tree_augmented_naive_bayes_alpha_1": {},
        "masked_input_logistic_regression_C_0_1": {},
    }
    for cap, (values, known, y) in scenarios.items():
        bn_probabilities = score_bernoulli(values, known, priors, conditional)
        results_by_candidate["bernoulli_naive_bayes_alpha_1"][str(cap)] = (
            summarize_predictions(bn_probabilities, y, labels, known)
        )

        tan_probabilities = score_tan(values, known, tan_models)
        results_by_candidate["tree_augmented_naive_bayes_alpha_1"][str(cap)] = (
            summarize_predictions(tan_probabilities, y, labels, known)
        )

        model_input = np.concatenate([values, known.astype(np.int8)], axis=1)
        raw_probabilities = masked_logistic.predict_proba(model_input)
        lr_probabilities = np.zeros((len(y), len(labels)), dtype=float)
        for model_column, label in enumerate(masked_logistic.classes_):
            lr_probabilities[:, label_to_index[label]] = raw_probabilities[:, model_column]
        results_by_candidate["masked_input_logistic_regression_C_0_1"][str(cap)] = (
            summarize_predictions(lr_probabilities, y, labels, known)
        )

    train_priors = {label: float(priors[i]) for i, label in enumerate(labels)}
    prior_top1 = max(train_priors, key=train_priors.get)
    no_positive_labels = test.loc[test_positive_count == 0, target].to_numpy()
    all_unknown_summary = {
        "rows": no_positive_rows,
        "fraction_of_test": no_positive_rows / len(test),
        "training_prior_top1_label": prior_top1,
        "prior_top1_accuracy_on_these_rows": (
            float(np.mean(no_positive_labels == prior_top1)) if len(no_positive_labels) else None
        ),
    }

    report = {
        "report_type": "v2_partial_input_test_evaluation_exploratory",
        "test_rows": len(test),
        "test_diseases_present": sorted(set(test[target].unique())),
        "test_diseases_absent": sorted(set(labels) - set(test[target].unique())),
        "test_rows_with_at_least_one_positive_feature": int(len(positive_test)),
        "test_class_support_with_positive_features": {
            str(label): int(count)
            for label, count in positive_test[target].value_counts().sort_index().items()
        },
        "diseases_without_positive_feature_rows_in_test": sorted(
            set(labels) - set(positive_test[target].unique())
        ),
        "all_unknown_test_rows": all_unknown_summary,
        "candidate_settings_frozen_from_validation": {
            "bernoulli_alpha": 1.0,
            "tree_augmented_naive_bayes_alpha": 1.0,
            "masked_input_logistic_C": 0.1,
        },
        "repeats_per_row_and_cap": REPEATS,
        "max_known_positive_feature_caps": list(CAPS),
        "scenario_definition": (
            "For each test row with at least one positive feature, randomly keep up to the cap "
            "of its positive features. Every other feature is unknown; no absent feature is inferred."
        ),
        "metrics_by_candidate_then_cap": results_by_candidate,
        "test_results_used_to_tune_or_select_candidates": False,
        "test_set_reuse_note": (
            "This is an exploratory evaluation. The project has previously inspected test results "
            "for other models, so it is not a pristine one-time final holdout for the overall project."
        ),
        "limitations": [
            "The scenario selects observed positives from each true test row; it does not test symptom-text matching.",
            "A disease with no positive-feature test examples cannot be assessed in the positive-symptom scenarios.",
            "Model scores are rankings and have not been calibrated as clinical probabilities.",
        ],
    }
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Test rows: {len(test)}; positive-feature rows: {len(positive_test)}; all-unknown rows: {no_positive_rows}")
    print(f"Diseases absent from test: {report['test_diseases_absent']}")
    for candidate, caps in results_by_candidate.items():
        print(candidate)
        for cap, metrics in caps.items():
            print(
                f"  max {cap} (avg {metrics['average_known_positive_features']:.2f} known): "
                f"top1={metrics['top1_accuracy']:.3f}; top5={metrics['top5_accuracy']:.3f}"
            )
    print(f"Saved exploratory test report: {REPORT_FILE}")


if __name__ == "__main__":
    main()

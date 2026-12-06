"""Fit V2 Logistic Regression to inputs with explicit unknown masks.

The training script creates simulated partial reports from train.csv only.
It selects up to four observed positive features and up to four explicitly
observed negative features per source row. Unselected features remain unknown.
No validation or test rows are used to fit the model.
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parents[2]
FEATURE_CONFIG = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_CONFIG = ROOT / "config" / "v2" / "disease_scope.json"
TRAIN_CSV = ROOT / "data" / "processed" / "v2" / "train.csv"
MODEL_OUTPUT = ROOT / "models" / "v2" / "partial_input_logistic.pkl"

RANDOM_SEED = 20261013
POSITIVE_CAPS = (1, 2, 3, 4)
MAX_OBSERVED_NEGATIVES = 4
LOGISTIC_C = 0.1


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_training_data(
    frame: pd.DataFrame, target: str, features: list[str], labels: list[str]
) -> None:
    if frame.empty:
        raise ValueError("V2 train.csv is empty.")
    if frame.columns.tolist() != [target, *features]:
        raise ValueError("V2 train.csv columns/order do not match the approved schema.")
    if frame[target].isna().any() or set(frame[target].unique()) != set(labels):
        raise ValueError("V2 train.csv must contain all 36 approved disease labels.")
    if frame[features].isna().any().any():
        raise ValueError("V2 train.csv features cannot be missing.")
    if not frame[features].isin([0, 1]).all().all():
        raise ValueError("V2 train.csv features must all be binary 0/1.")


def make_partial_examples(
    complete_values: np.ndarray,
    labels: np.ndarray,
    positive_caps: tuple[int, ...] = POSITIVE_CAPS,
    max_negative_count: int = MAX_OBSERVED_NEGATIVES,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Augment complete train vectors into value-plus-known-mask examples.

    A known symptom value is stored in the first 47 positions. The second 47
    positions indicate whether the corresponding feature was actually observed.
    Thus unknown is represented as (value=0, known=0), while an explicit no is
    (value=0, known=1); these states are never conflated.
    """
    rng = np.random.default_rng(seed)
    n_rows, n_features = complete_values.shape
    partial_values = np.zeros((n_rows * len(positive_caps), n_features), dtype=np.int8)
    known_masks = np.zeros_like(partial_values)
    partial_labels = np.empty(n_rows * len(positive_caps), dtype=labels.dtype)

    output_row = 0
    for cap in positive_caps:
        for row, disease in zip(complete_values, labels):
            positive_indices = np.flatnonzero(row == 1)
            negative_indices = np.flatnonzero(row == 0)
            selected_positives = (
                rng.choice(positive_indices, size=min(cap, len(positive_indices)), replace=False)
                if len(positive_indices)
                else np.empty(0, dtype=int)
            )
            n_negatives = int(rng.integers(0, max_negative_count + 1))
            selected_negatives = (
                rng.choice(negative_indices, size=min(n_negatives, len(negative_indices)), replace=False)
                if len(negative_indices) and n_negatives
                else np.empty(0, dtype=int)
            )

            partial_values[output_row, selected_positives] = 1
            known_masks[output_row, selected_positives] = 1
            # Negative feature values remain 0; the known mask marks explicit answers.
            known_masks[output_row, selected_negatives] = 1
            partial_labels[output_row] = disease
            output_row += 1

    model_inputs = np.concatenate([partial_values, known_masks], axis=1)
    return model_inputs, partial_labels


def main() -> None:
    feature_config = json.loads(FEATURE_CONFIG.read_text(encoding="utf-8"))
    disease_config = json.loads(DISEASE_CONFIG.read_text(encoding="utf-8"))
    features = [item["name"] for item in feature_config["features"]]
    labels = [item["raw_label"] for item in disease_config["diseases"]]
    target = feature_config["target_column"]
    if len(features) != 47 or len(set(features)) != 47:
        raise ValueError("Expected exactly 47 unique V2 input features.")
    if len(labels) != 36 or len(set(labels)) != 36:
        raise ValueError("Expected exactly 36 unique V2 disease labels.")

    train = pd.read_csv(TRAIN_CSV)
    validate_training_data(train, target, features, labels)
    training_values = train[features].to_numpy(dtype=np.int8)
    training_labels = train[target].to_numpy()
    masked_inputs, masked_labels = make_partial_examples(training_values, training_labels)

    model = LogisticRegression(
        C=LOGISTIC_C,
        solver="lbfgs",
        max_iter=1000,
        tol=1e-4,
        random_state=RANDOM_SEED,
    )
    model.fit(masked_inputs, masked_labels)

    artifact = {
        "model": model,
        "features": features,
        "disease_labels": labels,
        "raw_to_canonical_label": {
            item["raw_label"]: item["canonical_label"]
            for item in disease_config["diseases"]
        },
        "metadata": {
            "model_type": "multinomial_logistic_regression_for_partial_inputs",
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
            "joblib_version": joblib.__version__,
            "schema_version": feature_config["schema_version"],
            "training_partition": "data/processed/v2/train.csv",
            "training_rows": len(train),
            "training_csv_sha256": sha256(TRAIN_CSV),
            "augmented_training_rows": len(masked_inputs),
            "feature_layout": "47 values followed by 47 observed-state indicators",
            "unknown_representation": "value=0 and observed=0",
            "explicit_no_representation": "value=0 and observed=1",
            "positive_caps": list(POSITIVE_CAPS),
            "maximum_observed_negative_answers": MAX_OBSERVED_NEGATIVES,
            "random_seed": RANDOM_SEED,
            "C": LOGISTIC_C,
            "solver": "lbfgs",
            "validation_or_test_used_for_fitting": False,
        },
    }

    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_OUTPUT)
    print(f"Training rows: {len(train)}")
    print(f"Masked training examples: {len(masked_inputs)}")
    print(f"Features per partial input: {len(features)} values + {len(features)} known flags")
    print(f"Model classes: {len(model.classes_)}")
    print(f"Saved model artifact: {MODEL_OUTPUT}")
    print("Only train.csv was used for fitting.")


if __name__ == "__main__":
    main()

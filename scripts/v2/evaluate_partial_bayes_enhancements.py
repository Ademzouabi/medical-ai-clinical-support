"""Compare V2 models for users who report a few positive symptoms.

Uses only train.csv and validation.csv. It audits surprising map associations
against the raw source, tunes Bernoulli smoothing, compares a class-specific
Tree-Augmented Naive Bayes model, and trains a classifier on masked examples.
The untouched test partition is never opened.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "v2"
FEATURE_CONFIG = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_CONFIG = ROOT / "config" / "v2" / "disease_scope.json"
SPLIT_AUDIT = DATA_DIR / "split_audit.json"
TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
RAW_FILE = (
    ROOT / "data" / "raw" / "Final_Augmented_dataset_Diseases_and_Symptoms.csv"
    / "Final_Augmented_dataset_Diseases_and_Symptoms.csv"
)
REPORT_FILE = ROOT / "data" / "evaluation" / "v2" / "partial_bayes_enhancements_validation.json"
SEED = 20261013
REPEATS = 10
CAPS = (1, 2, 3, 4)
ALPHAS = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
PARTIAL_LOGISTIC_C = (0.1, 1.0, 10.0)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_data(train: pd.DataFrame, validation: pd.DataFrame, target: str,
                  features: list[str], labels: list[str]) -> None:
    expected = [target, *features]
    for name, frame in (("train", train), ("validation", validation)):
        if frame.columns.tolist() != expected:
            raise ValueError(f"{name}.csv columns do not match the approved V2 schema.")
        if frame.empty or frame.isna().any().any():
            raise ValueError(f"{name}.csv is empty or contains missing values.")
        if set(frame[target].unique()) != set(labels):
            raise ValueError(f"{name}.csv does not contain exactly the 36 approved labels.")
        if not frame[features].isin([0, 1]).all().all():
            raise ValueError(f"{name}.csv has non-binary feature values.")

    train_vectors = set(train[features].itertuples(index=False, name=None))
    validation_vectors = set(validation[features].itertuples(index=False, name=None))
    if train_vectors.intersection(validation_vectors):
        raise ValueError("Exact symptom vectors overlap between train and validation.")


def make_scenarios(frame: pd.DataFrame, target: str, features: list[str],
                   cap: int, repeats: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep up to cap randomly selected positive features; every other feature is unknown."""
    matrix = frame[features].to_numpy(dtype=np.int8)
    labels = frame[target].to_numpy()
    positive_indices = [np.flatnonzero(row) for row in matrix]
    keep_rows = [i for i, idx in enumerate(positive_indices) if len(idx) > 0]
    rng = np.random.default_rng(seed)
    values, known, y = [], [], []
    for row_index in keep_rows:
        positives = positive_indices[row_index]
        n_keep = min(cap, len(positives))
        for _ in range(repeats):
            selected = rng.choice(positives, size=n_keep, replace=False)
            observed = np.zeros(len(features), dtype=np.bool_)
            observed[selected] = True
            one_row = np.zeros(len(features), dtype=np.int8)
            one_row[selected] = 1
            values.append(one_row)
            known.append(observed)
            y.append(labels[row_index])
    return np.asarray(values), np.asarray(known), np.asarray(y)


def summarize_predictions(probabilities: np.ndarray, y: np.ndarray,
                          labels: list[str], known: np.ndarray) -> dict[str, float | int]:
    order = np.argsort(-probabilities, axis=1)
    label_array = np.asarray(labels)
    predicted = label_array[order[:, 0]]
    top3 = label_array[order[:, :3]]
    top5 = label_array[order[:, :5]]
    supported_labels = [label for label in labels if np.any(y == label)]
    recalls = []
    for label in supported_labels:
        class_rows = y == label
        recalls.append(float(np.mean(predicted[class_rows] == label)) if class_rows.any() else 0.0)
    recalls_all_classes = [
        float(np.mean(predicted[y == label] == label)) if np.any(y == label) else 0.0
        for label in labels
    ]
    return {
        "scenarios": int(len(y)),
        "classes_supported_in_these_scenarios": len(supported_labels),
        "average_known_positive_features": float(known.sum(axis=1).mean()),
        "top1_accuracy": float(accuracy_score(y, predicted)),
        "top3_accuracy": float(np.mean(np.any(top3 == y[:, None], axis=1))),
        "top5_accuracy": float(np.mean(np.any(top5 == y[:, None], axis=1))),
        "macro_recall": float(np.mean(recalls)),
        "macro_recall_all_36_classes": float(np.mean(recalls_all_classes)),
        "macro_f1_top1": float(f1_score(y, predicted, labels=supported_labels, average="macro", zero_division=0)),
    }


def bernoulli_probabilities(train_x: np.ndarray, train_y: np.ndarray,
                            labels: list[str], alpha: float) -> tuple[np.ndarray, np.ndarray]:
    priors = np.empty(len(labels), dtype=float)
    conditional = np.empty((len(labels), train_x.shape[1]), dtype=float)
    for i, label in enumerate(labels):
        selected = train_y == label
        count = int(selected.sum())
        priors[i] = count / len(train_y)
        conditional[i] = (train_x[selected].sum(axis=0) + alpha) / (count + 2 * alpha)
    return priors, conditional


def score_bernoulli(values: np.ndarray, known: np.ndarray, priors: np.ndarray,
                    conditional: np.ndarray) -> np.ndarray:
    log_p = np.log(conditional)
    log_not_p = np.log1p(-conditional)
    observed_values = values * known
    observed_zeros = (1 - values) * known
    scores = (
        np.log(priors)[None, :]
        + observed_values @ log_p.T
        + observed_zeros @ log_not_p.T
    )
    scores -= scores.max(axis=1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def maximum_spanning_tree(weights: np.ndarray) -> list[tuple[int, int]]:
    """Deterministic Kruskal maximum spanning tree over symptom features."""
    n_features = weights.shape[0]
    edges = [(float(weights[i, j]), i, j)
             for i in range(n_features) for j in range(i + 1, n_features)]
    edges.sort(key=lambda edge: (-edge[0], edge[1], edge[2]))
    parent = list(range(n_features))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    tree = []
    for _, left, right in edges:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left
            tree.append((left, right))
            if len(tree) == n_features - 1:
                break
    return tree


def fit_tan(train_x: np.ndarray, train_y: np.ndarray, labels: list[str],
            alpha: float = 1.0) -> list[dict[str, object]]:
    """Fit one class-conditional tree-augmented Bernoulli model per disease."""
    models = []
    n_features = train_x.shape[1]
    for label in labels:
        class_x = train_x[train_y == label]
        count = len(class_x)
        weights = np.zeros((n_features, n_features), dtype=float)
        for left in range(n_features):
            for right in range(left + 1, n_features):
                counts = np.bincount(
                    2 * class_x[:, left] + class_x[:, right], minlength=4
                ).reshape(2, 2).astype(float)
                joint = counts + alpha
                joint /= joint.sum()
                p_left = joint.sum(axis=1)
                p_right = joint.sum(axis=0)
                weights[left, right] = weights[right, left] = float(
                    np.sum(joint * np.log(joint / (p_left[:, None] * p_right[None, :])))
                )

        undirected = maximum_spanning_tree(weights)
        adjacency = [[] for _ in range(n_features)]
        for left, right in undirected:
            adjacency[left].append(right)
            adjacency[right].append(left)
        root = 0
        parents = [-2] * n_features
        parents[root] = -1
        order = [root]
        for node in order:
            for child in sorted(adjacency[node]):
                if parents[child] == -2:
                    parents[child] = node
                    order.append(child)

        root_probability = (class_x[:, root].sum() + alpha) / (count + 2 * alpha)
        transitions: dict[int, np.ndarray] = {}
        for child in range(n_features):
            parent_node = parents[child]
            if parent_node < 0:
                continue
            counts = np.bincount(
                2 * class_x[:, parent_node] + class_x[:, child], minlength=4
            ).reshape(2, 2).astype(float)
            transitions[child] = (counts + alpha) / (counts.sum(axis=1, keepdims=True) + 2 * alpha)

        children = [[] for _ in range(n_features)]
        for child, parent_node in enumerate(parents):
            if parent_node >= 0:
                children[parent_node].append(child)
        models.append({
            "prior": count / len(train_y),
            "root": root,
            "root_probability": float(root_probability),
            "parents": parents,
            "children": children,
            "order": order,
            "transitions": transitions,
        })
    return models


def score_tan(values: np.ndarray, known: np.ndarray,
              models: list[dict[str, object]], batch_size: int = 1024) -> np.ndarray:
    """Exact sum-product evidence likelihoods for partially observed tree models."""
    all_probabilities = np.empty((len(values), len(models)), dtype=float)
    for start in range(0, len(values), batch_size):
        stop = min(start + batch_size, len(values))
        batch_values, batch_known = values[start:stop], known[start:stop]
        log_scores = np.empty((stop - start, len(models)), dtype=float)
        for class_index, model in enumerate(models):
            children = model["children"]
            order = model["order"]
            transitions = model["transitions"]
            messages: dict[int, np.ndarray] = {}
            for node in reversed(order):
                evidence = np.ones((stop - start, 2), dtype=float)
                observed = batch_known[:, node]
                node_values = batch_values[:, node]
                evidence[observed & (node_values == 0), 1] = 0.0
                evidence[observed & (node_values == 1), 0] = 0.0
                for child in children[node]:
                    evidence *= messages[child] @ transitions[child].T
                if node == model["root"]:
                    p_root_one = model["root_probability"]
                    likelihood = evidence[:, 0] * (1 - p_root_one) + evidence[:, 1] * p_root_one
                else:
                    messages[node] = evidence @ transitions[node].T
            log_scores[:, class_index] = np.log(model["prior"]) + np.log(likelihood)
        log_scores -= log_scores.max(axis=1, keepdims=True)
        probabilities = np.exp(log_scores)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        all_probabilities[start:stop] = probabilities
    return all_probabilities


def make_masked_training_set(train_x: np.ndarray, train_y: np.ndarray,
                             caps: tuple[int, ...], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Create reproducible positive-only partial reports with explicit known masks."""
    rng = np.random.default_rng(seed)
    values_out, known_out, labels_out = [], [], []
    for cap in caps:
        for row, label in zip(train_x, train_y):
            positives = np.flatnonzero(row)
            observed = np.zeros(train_x.shape[1], dtype=np.int8)
            values = np.zeros(train_x.shape[1], dtype=np.int8)
            if len(positives):
                selected = rng.choice(positives, size=min(cap, len(positives)), replace=False)
                observed[selected] = 1
                values[selected] = 1
            values_out.append(values)
            known_out.append(observed)
            labels_out.append(label)
    x_masked = np.concatenate([np.asarray(values_out), np.asarray(known_out)], axis=1)
    return x_masked, np.asarray(labels_out)


def audit_raw_common_cold(features_config: dict, disease_config: dict,
                          mapped_train: pd.DataFrame) -> dict[str, object]:
    """Check map rates in raw rows that belong to the training partition only."""
    feature_info = {item["name"]: item["source_column"] for item in features_config["features"]}
    selected_features = ["chills", "wheezing", "headache", "nasal_congestion",
                         "sore_throat", "fever", "cough", "vomiting"]
    source_columns = list(feature_info.values())
    raw = pd.read_csv(RAW_FILE, usecols=[disease_config["raw_target_column"], *source_columns])
    target = disease_config["raw_target_column"]
    raw_labels = {item["raw_label"] for item in disease_config["diseases"]}
    raw = raw[raw[target].isin(raw_labels)].copy()
    raw = raw.rename(columns={source: feature for feature, source in feature_info.items()})
    feature_names = [item["name"] for item in features_config["features"]]
    train_keys = set(zip(
        mapped_train["disease"],
        mapped_train[feature_names].itertuples(index=False, name=None),
    ))
    raw_keys = zip(raw[target], raw[feature_names].itertuples(index=False, name=None))
    keep = np.fromiter((key in train_keys for key in raw_keys), dtype=np.bool_, count=len(raw))
    raw_train = raw.loc[keep]
    if len(raw_train) != len(mapped_train):
        raise ValueError("Raw source rows matched to train do not equal train.csv row count.")
    common_cold_raw_label = next(
        item["raw_label"] for item in disease_config["diseases"]
        if item["canonical_label"].casefold() == "common cold"
    )
    raw_class = raw_train[raw_train[target] == common_cold_raw_label]
    raw_other = raw_train[raw_train[target] != common_cold_raw_label]
    train_class = mapped_train[mapped_train["disease"] == common_cold_raw_label]
    return {
        "raw_train_rows_matched": int(len(raw_train)),
        "raw_common_cold_rows": int(len(raw_class)),
        "training_common_cold_rows": int(len(train_class)),
        "rates": {
            feature: {
                "raw_common_cold_train_rows": float(raw_class[feature].mean()),
                "raw_other_35_diseases_train_rows": float(raw_other[feature].mean()),
                "training_common_cold": float(train_class[feature].mean()),
            }
            for feature in selected_features
        },
        "interpretation": (
            "The unusual associations are present in the raw source and replicate in train; "
            "this verifies provenance, not clinical correctness."
        ),
    }


def evaluate_all() -> dict[str, object]:
    feature_config = json.loads(FEATURE_CONFIG.read_text(encoding="utf-8"))
    disease_config = json.loads(DISEASE_CONFIG.read_text(encoding="utf-8"))
    split_audit = json.loads(SPLIT_AUDIT.read_text(encoding="utf-8"))
    if sha256(FEATURE_CONFIG) != split_audit["feature_schema_sha256"]:
        raise ValueError("Feature schema checksum differs from the approved grouped split.")
    if sha256(DISEASE_CONFIG) != split_audit["disease_scope_sha256"]:
        raise ValueError("Disease scope checksum differs from the approved grouped split.")

    target = feature_config["target_column"]
    features = [item["name"] for item in feature_config["features"]]
    labels = [item["raw_label"] for item in disease_config["diseases"]]
    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)
    validate_data(train, validation, target, features, labels)
    if split_audit.get("checks", {}).get("saved_vector_groups_do_not_overlap") is not True:
        raise ValueError("The split audit does not confirm grouped partition isolation.")
    partition_audit = split_audit.get("partitions", {})
    if len(train) != partition_audit.get("train", {}).get("row_count"):
        raise ValueError("train.csv row count differs from the split audit.")
    if len(validation) != partition_audit.get("validation", {}).get("row_count"):
        raise ValueError("validation.csv row count differs from the split audit.")
    train_x, train_y = train[features].to_numpy(dtype=np.int8), train[target].to_numpy()
    val_positive_count = validation[features].sum(axis=1).to_numpy()
    active_validation = validation.loc[val_positive_count > 0].reset_index(drop=True)
    empty_count = int((val_positive_count == 0).sum())

    # Generate the same validation masks for every model and alpha value.
    scenarios = {}
    for cap in CAPS:
        scenarios[cap] = make_scenarios(
            active_validation, target, features, cap, REPEATS, SEED + cap
        )

    # 1) Verify the surprising common-cold rates against raw source columns.
    raw_audit = audit_raw_common_cold(feature_config, disease_config, train)

    # 2) Tune only the Bernoulli smoothing alpha on validation partial reports.
    alpha_results = {}
    for alpha in ALPHAS:
        priors, conditional = bernoulli_probabilities(train_x, train_y, labels, alpha)
        cap_metrics = {}
        for cap, (values, known, y) in scenarios.items():
            probabilities = score_bernoulli(values, known, priors, conditional)
            cap_metrics[str(cap)] = summarize_predictions(probabilities, y, labels, known)
        alpha_results[str(alpha)] = cap_metrics

    # 3) Fit class-specific TAN structures using train only, then marginalize unknowns.
    tan_models = fit_tan(train_x, train_y, labels, alpha=1.0)
    tan_results = {}
    for cap, (values, known, y) in scenarios.items():
        probabilities = score_tan(values, known, tan_models)
        tan_results[str(cap)] = summarize_predictions(probabilities, y, labels, known)

    # 4) Train multinomial logistic regression on masked positive-only examples.
    masked_train_x, masked_train_y = make_masked_training_set(train_x, train_y, CAPS, SEED)
    partial_logistic_results = {}
    for c_value in PARTIAL_LOGISTIC_C:
        model = LogisticRegression(
            C=c_value, solver="lbfgs", max_iter=1000, tol=1e-4,
            random_state=SEED,
        )
        model.fit(masked_train_x, masked_train_y)
        cap_metrics = {}
        for cap, (values, known, y) in scenarios.items():
            model_input = np.concatenate([values, known.astype(np.int8)], axis=1)
            raw_probabilities = model.predict_proba(model_input)
            probabilities = np.zeros((len(y), len(labels)), dtype=float)
            label_to_index = {label: index for index, label in enumerate(labels)}
            for model_column, label in enumerate(model.classes_):
                probabilities[:, label_to_index[label]] = raw_probabilities[:, model_column]
            cap_metrics[str(cap)] = summarize_predictions(probabilities, y, labels, known)
        partial_logistic_results[str(c_value)] = cap_metrics

    # A no-symptom input cannot be symptom-informed; report it separately.
    no_evidence_priors, _ = bernoulli_probabilities(train_x, train_y, labels, 1.0)
    val_empty_labels = validation.loc[val_positive_count == 0, target].to_numpy()
    no_evidence_top1 = labels[int(np.argmax(no_evidence_priors))]
    no_evidence_metrics = {
        "rows": empty_count,
        "fraction_of_validation": empty_count / len(validation),
        "prior_top1_disease": no_evidence_top1,
        "top1_accuracy_on_all_unknown_rows": float(np.mean(val_empty_labels == no_evidence_top1)),
        "note": "These rows are separate from positive-symptom scenarios; they contain no observed evidence.",
    }

    report = {
        "report_type": "v2_partial_input_model_comparison",
        "data_used": ["train.csv", "validation.csv", "approved raw dataset source columns"],
        "test_partition_opened": False,
        "seed": SEED,
        "repeats_per_validation_row_and_cap": REPEATS,
        "caps_max_known_positive_symptoms": list(CAPS),
        "validation_rows": len(validation),
        "positive_symptom_validation_rows": int(len(active_validation)),
        "positive_symptom_validation_class_support": {
            str(label): int(count)
            for label, count in active_validation[target].value_counts().sort_index().items()
        },
        "diseases_without_positive_symptom_rows_in_validation": sorted(
            set(labels) - set(active_validation[target].unique())
        ),
        "all_unknown_validation": no_evidence_metrics,
        "raw_source_map_audit": raw_audit,
        "bernoulli_alpha_grid": list(ALPHAS),
        "bernoulli_results_by_alpha_then_cap": alpha_results,
        "tree_augmented_naive_bayes_alpha": 1.0,
        "tree_augmented_naive_bayes_results_by_cap": tan_results,
        "masked_input_logistic_C_grid": list(PARTIAL_LOGISTIC_C),
        "masked_input_logistic_results_by_C_then_cap": partial_logistic_results,
        "scenario_definition": (
            "For each validation row with at least one positive feature, randomly keep up to the cap "
            "of its positive features; every other feature is unknown. No negative feature values are supplied."
        ),
        "limitations": [
            "Associations verified in the raw source may still be clinically implausible or reflect source-generation artifacts.",
            "The random positive subset is a controlled simulation, not real user language or a curated disease-specific report.",
            "Validation metrics were used to compare candidates; they are not final test results.",
            "Normalized Naive Bayes scores are not guaranteed to be calibrated clinical probabilities.",
        ],
    }
    return report


def main() -> None:
    report = evaluate_all()
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Validation rows with at least one positive feature: {report['positive_symptom_validation_rows']}")
    print(f"All-unknown rows reported separately: {report['all_unknown_validation']['rows']}")
    print("Bernoulli alpha results (top-1 / top-5):")
    for alpha, cap_results in report["bernoulli_results_by_alpha_then_cap"].items():
        summary = " | ".join(
            f"cap {cap}: {metrics['top1_accuracy']:.3f}/{metrics['top5_accuracy']:.3f}"
            for cap, metrics in cap_results.items()
        )
        print(f"  alpha={alpha}: {summary}")
    print("TAN results (top-1 / top-5):")
    for cap, metrics in report["tree_augmented_naive_bayes_results_by_cap"].items():
        print(f"  cap {cap}: {metrics['top1_accuracy']:.3f}/{metrics['top5_accuracy']:.3f}")
    print("Masked-input logistic results (top-1 / top-5):")
    for c_value, cap_results in report["masked_input_logistic_results_by_C_then_cap"].items():
        summary = " | ".join(
            f"cap {cap}: {metrics['top1_accuracy']:.3f}/{metrics['top5_accuracy']:.3f}"
            for cap, metrics in cap_results.items()
        )
        print(f"  C={c_value}: {summary}")
    print(f"Saved report: {REPORT_FILE}")


if __name__ == "__main__":
    main()

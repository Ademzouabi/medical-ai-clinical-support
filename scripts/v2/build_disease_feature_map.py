"""Build a training-only V2 disease–symptom association map.

The map reports dataset associations, not medical causation. It is intended
to make the Bernoulli model's feature relationships inspectable and provide
an evidence base for later follow-up-question ranking.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FEATURE_SCHEMA = ROOT / "config" / "v2" / "feature_schema.json"
DISEASE_SCOPE = ROOT / "config" / "v2" / "disease_scope.json"
TRAIN_CSV = ROOT / "data" / "processed" / "v2" / "train.csv"
OUTPUT_DIR = ROOT / "reports" / "v2"
CSV_OUTPUT = OUTPUT_DIR / "disease_feature_associations.csv"
JSON_OUTPUT = OUTPUT_DIR / "disease_feature_map.json"
ALPHA = 1.0


def main() -> None:
    feature_config = json.loads(FEATURE_SCHEMA.read_text(encoding="utf-8"))
    disease_config = json.loads(DISEASE_SCOPE.read_text(encoding="utf-8"))
    features = [item["name"] for item in feature_config["features"]]
    diseases = disease_config["diseases"]
    raw_labels = [item["raw_label"] for item in diseases]

    if len(features) != 47 or len(set(features)) != 47:
        raise ValueError("Expected the approved 47 unique V2 features.")
    if len(raw_labels) != 36 or len(set(raw_labels)) != 36:
        raise ValueError("Expected the approved 36 unique V2 raw disease labels.")

    # Only the training partition contributes to any association estimate.
    train = pd.read_csv(TRAIN_CSV)
    expected_columns = [disease_config["target_column"], *features]
    if train.columns.tolist() != expected_columns:
        raise ValueError("train.csv columns do not match the V2 schema and order.")
    if train.empty or train.isna().any().any():
        raise ValueError("train.csv is empty or contains missing values.")
    if set(train[disease_config["target_column"]].unique()) != set(raw_labels):
        raise ValueError("train.csv must contain exactly the approved disease labels.")
    if not all(train[name].isin([0, 1]).all() for name in features):
        raise ValueError("Every V2 feature in train.csv must be binary 0/1.")

    target = disease_config["target_column"]
    rows: list[dict[str, object]] = []
    disease_maps: dict[str, list[dict[str, object]]] = {}
    total_rows = len(train)

    for disease in diseases:
        raw_label = disease["raw_label"]
        canonical_label = disease["canonical_label"]
        in_class = train[target].eq(raw_label)
        class_count = int(in_class.sum())
        other_count = total_rows - class_count
        if class_count == 0 or other_count == 0:
            raise ValueError(f"Cannot compare support for {raw_label!r}.")

        class_records = []
        for feature in features:
            in_count = int(train.loc[in_class, feature].sum())
            out_count = int(train.loc[~in_class, feature].sum())

            # Beta(1,1) smoothing keeps probabilities finite, including rare features.
            p_in = (in_count + ALPHA) / (class_count + 2 * ALPHA)
            p_out = (out_count + ALPHA) / (other_count + 2 * ALPHA)
            log2_lr = math.log2(p_in / p_out)

            class_records.append(
                {
                    "feature": feature,
                    "positive_rows_in_disease": in_count,
                    "disease_rows": class_count,
                    "p_feature_given_disease": p_in,
                    "p_feature_given_other_diseases": p_out,
                    "prevalence_difference": p_in - p_out,
                    "prevalence_ratio": p_in / p_out,
                    "log2_likelihood_ratio": log2_lr,
                }
            )

        # Rank features that are unusually frequent for this class first.
        class_records.sort(
            key=lambda item: (-float(item["log2_likelihood_ratio"]), str(item["feature"]))
        )
        for rank, record in enumerate(class_records, start=1):
            output_record = {
                "canonical_disease": canonical_label,
                "raw_disease_label": raw_label,
                "association_rank": rank,
                "training_rows_for_disease": class_count,
                **record,
            }
            rows.append(output_record)
        disease_maps[canonical_label] = class_records

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CSV_OUTPUT, index=False, float_format="%.10g")

    map_document = {
        "description": (
            "Training-only disease-feature associations. These are statistical "
            "relationships in this dataset, not medical causation or clinical guidance."
        ),
        "source_partition": "data/processed/v2/train.csv",
        "training_rows": total_rows,
        "smoothing_alpha": ALPHA,
        "ranking": "descending log2(P(feature|disease) / P(feature|other diseases))",
        "feature_order": features,
        "diseases": disease_maps,
    }
    JSON_OUTPUT.write_text(
        json.dumps(map_document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Training rows used: {total_rows}")
    print(f"Diseases mapped: {len(disease_maps)}")
    print(f"Features per disease: {len(features)}")
    print(f"CSV map: {CSV_OUTPUT}")
    print(f"JSON map: {JSON_OUTPUT}")
    print("Example: Common Cold's top 10 dataset-associated features")
    for rank, item in enumerate(disease_maps.get("Common cold", [])[:10], start=1):
        print(
            f"{rank}. {item['feature']}: "
            f"P(feature|disease)={item['p_feature_given_disease']:.3f}, "
            f"P(feature|others)={item['p_feature_given_other_diseases']:.3f}, "
            f"log2-LR={item['log2_likelihood_ratio']:.3f}"
        )


if __name__ == "__main__":
    main()

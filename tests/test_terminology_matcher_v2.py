"""Broad regression coverage for the V2 terminology state extractor.

Each subTest is an individual input/expected-state check. The generated checks
cover every preferred term and synonym in the V2 vocabulary, plus adversarial
assertion, uncertainty, speaker, and subtype cases.
"""

import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v2.terminology_matcher import FEATURES, extract_feature_states


VOCAB_PATH = ROOT / "data" / "terminology" / "terminology_v2.json"
VOCABULARY = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["features"]


class V2TerminologyMatcherTests(unittest.TestCase):
    def assert_feature_state(self, text, feature, expected):
        states = extract_feature_states(text)
        self.assertEqual(states[feature], expected, msg=f"input={text!r}, feature={feature!r}")

    def test_returns_exact_schema_order_and_unknown_for_silence(self):
        states = extract_feature_states("I have no symptoms to report.")
        self.assertEqual(list(states), FEATURES)
        self.assertEqual(len(states), 47)
        self.assertTrue(all(value is None for value in states.values()))

    def test_every_preferred_term_detects_clear_presence_and_negation(self):
        cases = 0
        for entry in VOCABULARY:
            feature = entry["feature"]
            term = entry["preferred_term"]
            with self.subTest(kind="preferred-positive", feature=feature):
                self.assert_feature_state(f"I have {term}.", feature, 1)
            cases += 1
            with self.subTest(kind="preferred-negative", feature=feature):
                self.assert_feature_state(f"I do not have {term}.", feature, 0)
            cases += 1
        self.assertEqual(cases, 94)

    def test_every_synonym_detects_clear_presence_and_negation(self):
        cases = 0
        for entry in VOCABULARY:
            feature = entry["feature"]
            for synonym in entry.get("synonyms", []):
                with self.subTest(kind="synonym-positive", feature=feature, term=synonym):
                    self.assert_feature_state(f"I have {synonym}.", feature, 1)
                cases += 1
                with self.subTest(kind="synonym-negative", feature=feature, term=synonym):
                    self.assert_feature_state(f"I do not have {synonym}.", feature, 0)
                cases += 1
        self.assertGreaterEqual(cases, 150)

    def test_every_preferred_term_stays_unknown_when_uncertain_or_questioned(self):
        for entry in VOCABULARY:
            feature = entry["feature"]
            term = entry["preferred_term"]
            with self.subTest(kind="uncertain", feature=feature):
                self.assert_feature_state(f"I might have {term}.", feature, None)
            with self.subTest(kind="question", feature=feature):
                self.assert_feature_state(f"Could I have {term}?", feature, None)

    def test_every_preferred_term_is_ignored_when_attributed_to_another_person(self):
        for entry in VOCABULARY:
            feature = entry["feature"]
            term = entry["preferred_term"]
            with self.subTest(feature=feature):
                self.assert_feature_state(f"My mother has {term}.", feature, None)

    def test_unmentioned_features_are_never_assumed_absent(self):
        for entry in VOCABULARY:
            feature = entry["feature"]
            term = entry["preferred_term"]
            states = extract_feature_states(f"I have {term}.")
            with self.subTest(feature=feature):
                self.assertEqual(states[feature], 1)
                self.assertTrue(
                    all(value is None for name, value in states.items() if name != feature),
                    msg=f"Unmentioned features became known for input {term!r}",
                )

    def test_negation_and_positive_claims_respect_clause_boundaries(self):
        examples = [
            ("I have no fever, but I have cough.", "fever", 0),
            ("I have no fever, but I have cough.", "cough", 1),
            ("I do not have fever. I have cough.", "fever", 0),
            ("I do not have fever. I have cough.", "cough", 1),
            ("I deny chills; I have fatigue.", "chills", 0),
            ("I deny chills; I have fatigue.", "fatigue", 1),
            ("No fever, cough, or chills.", "fever", 0),
            ("No fever, cough, or chills.", "cough", 0),
            ("No fever, cough, or chills.", "chills", 0),
            ("I have fever but no cough or chills.", "fever", 1),
            ("I have fever but no cough or chills.", "cough", 0),
            ("I have fever but no cough or chills.", "chills", 0),
        ]
        for text, feature, expected in examples:
            with self.subTest(text=text, feature=feature):
                self.assert_feature_state(text, feature, expected)

    def test_conflicting_evidence_becomes_unknown(self):
        examples = [
            "I have fever. I do not have fever.",
            "I deny cough, then report cough.",
            "I have nausea, but I have no nausea.",
            "I have sharp chest pain. I do not have sharp chest pain.",
        ]
        features = ["fever", "cough", "nausea", "sharp chest pain"]
        for text, feature in zip(examples, features):
            with self.subTest(text=text):
                self.assert_feature_state(text, feature, None)

    def test_uncertain_mentions_do_not_spread_to_neighboring_symptoms(self):
        examples = [
            ("I have fever and might have cough.", "fever", 1),
            ("I have fever and might have cough.", "cough", None),
            ("I might have fever but I have cough.", "fever", None),
            ("I might have fever but I have cough.", "cough", 1),
        ]
        for text, feature, expected in examples:
            with self.subTest(text=text, feature=feature):
                self.assert_feature_state(text, feature, expected)

    def test_specific_pain_features_do_not_collapse_into_generic_pain(self):
        examples = [
            ("I have sharp chest pain.", "sharp chest pain", 1),
            ("I have sharp chest pain.", "burning chest pain", None),
            ("I have burning chest pain.", "burning chest pain", 1),
            ("I have burning chest pain.", "sharp chest pain", None),
            ("I have chest pain.", "sharp chest pain", None),
            ("I have chest pain.", "burning chest pain", None),
            ("I have sharp abdominal pain.", "sharp abdominal pain", 1),
            ("I have sharp abdominal pain.", "burning abdominal pain", None),
            ("I have abdominal pain.", "upper abdominal pain", None),
            ("I have abdominal pain.", "lower abdominal pain", None),
            ("I have upper abdominal pain.", "upper abdominal pain", 1),
            ("I have upper abdominal pain.", "lower abdominal pain", None),
        ]
        for text, feature, expected in examples:
            with self.subTest(text=text, feature=feature):
                self.assert_feature_state(text, feature, expected)

    def test_distinct_bleeding_and_urination_features_stay_distinct(self):
        examples = [
            ("I have bleeding between periods.", "intermenstrual bleeding", 1),
            ("I have bleeding between periods.", "spotting or bleeding during pregnancy", None),
            ("I am bleeding while pregnant.", "spotting or bleeding during pregnancy", 1),
            ("I am bleeding while pregnant.", "intermenstrual bleeding", None),
            ("I am urinating frequently.", "frequent urination", 1),
            ("I am urinating frequently.", "excessive urination at night", None),
            ("I have nocturia.", "excessive urination at night", 1),
            ("I have nocturia.", "frequent urination", None),
        ]
        for text, feature, expected in examples:
            with self.subTest(text=text, feature=feature):
                self.assert_feature_state(text, feature, expected)

    def test_invalid_input_type_is_rejected(self):
        with self.assertRaises(TypeError):
            extract_feature_states(None)


if __name__ == "__main__":
    unittest.main()

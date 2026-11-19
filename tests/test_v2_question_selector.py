"""Focused tests for the V2 follow-up question selector used by the API."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from v2 import question_selector as selector
from v2.partial_input_logistic_predictor import FEATURES, RAW_TO_CANONICAL_LABEL


def fake_ranking():
    """Return a valid, deterministic 36-class ranking for selector unit tests."""
    preferred = ["anxiety", "concussion", "common cold"]
    canonical_by_raw = RAW_TO_CANONICAL_LABEL
    ordered = [canonical_by_raw[label] for label in preferred]
    remaining = sorted(set(canonical_by_raw.values()) - set(ordered))
    names = ordered + remaining
    scores = [0.50, 0.30, 0.15] + [0.05 / len(remaining)] * len(remaining)
    return [
        {"disease": name, "score": score}
        for name, score in zip(names, scores)
    ]


class V2QuestionSelectorTests(unittest.TestCase):
    def setUp(self):
        self.states = {feature: None for feature in FEATURES}
        self.ranking = fake_ranking()
        self.predictor_patch = patch.object(selector, "predict_partial", return_value=self.ranking)
        self.predictor_patch.start()
        self.addCleanup(self.predictor_patch.stop)

    def test_returns_a_question_from_top_three_candidates_map(self):
        result = selector.select_next_question(self.states)

        self.assertIsNone(result["stop_reason"])
        question = result["question"]
        self.assertIn(question["feature"], FEATURES)
        self.assertIn("?", question["text"])
        self.assertTrue(question["mapped_candidate_diseases"])
        self.assertTrue(
            all(
                item["disease"] in {d["disease"] for d in self.ranking[:3]}
                and item["association_rank"] <= selector.MAP_ASSOCIATION_TOP_N
                for item in question["mapped_candidate_diseases"]
            )
        )
        self.assertEqual(len(result["candidate_diseases"]), selector.TOP_CANDIDATE_COUNT)

    def test_known_yes_and_known_no_features_are_never_reasked(self):
        known = self.states.copy()
        known["cough"] = 0
        known["fever"] = 1

        result = selector.select_next_question(known)

        self.assertNotIn(result["question"]["feature"], {"cough", "fever"})

    def test_unsure_answer_stays_unknown_but_asked_feature_is_not_repeated(self):
        original_states = self.states.copy()
        first = selector.select_next_question(self.states)
        first_feature = first["question"]["feature"]

        second = selector.select_next_question(
            self.states,
            asked_features=[first_feature],
        )

        self.assertIsNone(self.states[first_feature])
        self.assertNotEqual(second["question"]["feature"], first_feature)
        self.assertEqual(self.states, original_states)

    def test_stops_after_three_follow_up_questions(self):
        result = selector.select_next_question(
            self.states,
            asked_features=FEATURES[: selector.MAX_FOLLOW_UP_QUESTIONS],
        )

        self.assertIsNone(result["question"])
        self.assertEqual(result["stop_reason"], "follow_up_limit_reached")
        self.assertEqual(len(result["candidate_diseases"]), selector.TOP_CANDIDATE_COUNT)

    def test_stops_when_every_feature_is_already_known(self):
        known = {feature: 0 for feature in FEATURES}

        result = selector.select_next_question(known)

        self.assertIsNone(result["question"])
        self.assertEqual(result["stop_reason"], "no_unasked_candidate_mapped_features")

    def test_rejects_invalid_question_history(self):
        for asked in (["not_a_feature"], ["fever", "fever"], [1], "fever"):
            with self.subTest(asked=asked):
                with self.assertRaises((TypeError, ValueError)):
                    selector.select_next_question(self.states, asked_features=asked)

    def test_rejects_invalid_feature_states(self):
        invalid = self.states.copy()
        invalid["cough"] = True
        with self.assertRaises(ValueError):
            selector.select_next_question(invalid)


if __name__ == "__main__":
    unittest.main()

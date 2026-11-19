"""Realistic conversational and safety-context checks for V2 extraction."""

from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v2.terminology_matcher import extract_feature_states


class V2UserInputTests(unittest.TestCase):
    def test_conversational_phrasing(self):
        cases = [
            ("I'm running a fever and can't stop coughing.", {"fever": 1, "cough": 1}),
            ("I'm short of breath walking across the room.", {"dyspnea": 1}),
            ("My throat hurts when I talk.", {"sore_throat": 1}),
            ("My joints ache today.", {"joint_pain": 1}),
            ("My ankles are swollen.", {"peripheral_edema": 1}),
            ("I feel lightheaded.", {"dizziness": 1}),
            ("The skin on my arm is itchy.", {"pruritus": 1}),
            ("There's a sharp pain in my chest.", {"sharp chest pain": 1}),
            ("My chest has a burning feeling.", {"burning chest pain": 1}),
            ("I have pain in my lower abdomen.", {"lower abdominal pain": 1}),
            ("I've been throwing up since breakfast.", {"vomiting": 1}),
            ("I have pins and needles in my hand.", {"paresthesia": 1}),
            ("I keep waking up at night to pee.", {"excessive urination at night": 1}),
            ("I feel dizzy and sweaty.", {"dizziness": 1, "sweating": 1}),
            ("I'm spotting between periods.", {"intermenstrual bleeding": 1}),
        ]
        for text, expected in cases:
            states = extract_feature_states(text)
            with self.subTest(text=text):
                for feature, value in expected.items():
                    self.assertEqual(states[feature], value)

    def test_negation_contractions_and_explicit_resolution(self):
        cases = [
            ("I don't have a fever.", {"fever": 0}),
            ("I haven't had any nausea today.", {"nausea": 0}),
            ("No nausea or vomiting, just dizziness.", {"nausea": 0, "vomiting": 0, "dizziness": 1}),
            ("I no longer have a cough.", {"cough": 0}),
            ("The nausea went away.", {"nausea": 0}),
            ("My cough has stopped.", {"cough": 0}),
            ("I have fever, but no cough.", {"fever": 1, "cough": 0}),
        ]
        for text, expected in cases:
            states = extract_feature_states(text)
            with self.subTest(text=text):
                for feature, value in expected.items():
                    self.assertEqual(states[feature], value)

    def test_questions_hypotheticals_and_general_information_stay_unknown(self):
        cases = [
            ("Could this fever be causing my headache?", ["fever", "headache"]),
            ("Can fever cause nausea?", ["fever", "nausea"]),
            ("What causes chills?", ["chills"]),
            ("If I had a fever, should I stay home?", ["fever"]),
            ("I might have nausea.", ["nausea"]),
            ("My doctor asked whether I have a fever.", ["fever"]),
            ("The article says fever is common with this illness.", ["fever"]),
            ("Symptoms of flu include fever and cough.", ["fever", "cough"]),
            ("Fever and cough are common symptoms of flu.", ["fever", "cough"]),
            ("Fever can cause a headache.", ["fever", "headache"]),
            ("I have a fever?", ["fever"]),
            ("Do you have a fever.", ["fever"]),
            ("If I have a fever, should I rest.", ["fever"]),
        ]
        for text, features in cases:
            states = extract_feature_states(text)
            with self.subTest(text=text):
                for feature in features:
                    self.assertIsNone(states[feature])

    def test_speculation_about_diagnosis_does_not_erase_clear_symptom_report(self):
        states = extract_feature_states("Maybe this is a migraine; I have a headache.")
        self.assertEqual(states["headache"], 1)

    def test_uncertain_personal_claims_remain_unknown(self):
        cases = [
            "I think I have a fever.",
            "I don't think I have a fever.",
            "I probably have a cough.",
            "I don't know if I have nausea.",
            "I suspect I have chills.",
        ]
        features = ["fever", "fever", "cough", "nausea", "chills"]
        for text, feature in zip(cases, features):
            with self.subTest(text=text):
                self.assertIsNone(extract_feature_states(text)[feature])

    def test_negated_resolution_does_not_mark_symptom_absent(self):
        cases = [
            ("My cough has not stopped.", "cough"),
            ("The nausea never went away.", "nausea"),
        ]
        for text, feature in cases:
            with self.subTest(text=text):
                self.assertEqual(extract_feature_states(text)[feature], 1)

    def test_past_symptoms_are_not_mistaken_for_current_presence(self):
        cases = [
            ("I had a fever yesterday.", "fever"),
            ("I used to cough a lot.", "cough"),
            ("I had nausea last week.", "nausea"),
            ("I previously had sharp chest pain.", "sharp chest pain"),
        ]
        for text, feature in cases:
            with self.subTest(text=text):
                self.assertIsNone(extract_feature_states(text)[feature])

    def test_third_party_reports_are_not_assigned_to_the_user(self):
        cases = [
            ("My mother has a fever.", "fever"),
            ("My child is coughing.", "cough"),
            ("The patient has nausea.", "nausea"),
        ]
        for text, feature in cases:
            with self.subTest(text=text):
                self.assertIsNone(extract_feature_states(text)[feature])

    def test_unclear_generic_pain_does_not_get_a_specific_pain_label(self):
        cases = [
            ("My chest hurts.", ["sharp chest pain", "burning chest pain"]),
            ("My stomach is burning.", ["burning abdominal pain", "heartburn"]),
            ("My abdomen hurts.", ["sharp abdominal pain", "burning abdominal pain", "upper abdominal pain", "lower abdominal pain"]),
            ("It hurts when I swallow.", ["dysphagia"]),
        ]
        for text, features in cases:
            states = extract_feature_states(text)
            with self.subTest(text=text):
                for feature in features:
                    self.assertIsNone(states[feature])


if __name__ == "__main__":
    unittest.main()

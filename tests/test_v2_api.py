"""Route-level tests for V2 sessions where local ASGI sockets are unavailable."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
from pathlib import Path
import math
import sqlite3
import sys
import tempfile
import unittest

from fastapi import HTTPException
from pydantic import ValidationError


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

import api as app_api
from v2 import api as v2_api
from v2.disease_definitions import DISEASE_DEFINITIONS
from v2.partial_input_logistic_predictor import FEATURES
from v2.session_store import SessionStore


class V2ApiTests(unittest.TestCase):
    def setUp(self):
        self.original_sessions = v2_api.sessions
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.addCleanup(
            setattr,
            v2_api,
            "sessions",
            self.original_sessions,
        )

        database = Path(self.temporary_directory.name) / "test_sessions.sqlite3"
        v2_api.sessions = SessionStore(database)

    def test_v2_request_models_reject_extra_fields(self):
        with self.assertRaises(ValidationError):
            v2_api.V2CreateSessionRequest.model_validate(
                {"text": "fever", "unexpected": True}
            )

        with self.assertRaises(ValidationError):
            v2_api.V2SubmitAnswerRequest.model_validate(
                {"answer": "yes", "unexpected": True}
            )

    def test_create_session_returns_partial_ranking_and_mapped_question(self):
        state = v2_api.create_session(
            v2_api.V2CreateSessionRequest(text="I have a fever.")
        )

        self.assertEqual(state["version"], "v2")
        self.assertEqual(state["original_text"], "I have a fever.")
        self.assertEqual(state["feature_states"]["fever"], 1)
        self.assertEqual(state["known_feature_count"], 1)
        self.assertEqual(len(state["feature_states"]), len(FEATURES))
        self.assertEqual(len(state["differential"]), 3)
        self.assertEqual(
            state["model_scope"],
            {"symptom_count": 47, "condition_count": 36},
        )
        self.assertTrue(
            all(
                item["definition"] and item["source_url"]
                for item in state["differential"]
            )
        )
        self.assertIn("placed", state["explanation"])
        self.assertIn("not a diagnosis", state["explanation"])
        self.assertIsNotNone(state["next_question"])
        self.assertIn(state["next_question"]["feature"], FEATURES)
        self.assertTrue(state["next_question"]["mapped_candidate_diseases"])

    def test_unsure_stays_unknown_and_does_not_repeat_question(self):
        created = v2_api.create_session(v2_api.V2CreateSessionRequest(text=""))
        session_id = created["session_id"]
        asked_feature = created["next_question"]["feature"]

        updated = v2_api.answer_session(
            session_id, v2_api.V2SubmitAnswerRequest(answer="not sure")
        )

        self.assertIsNone(updated["feature_states"][asked_feature])
        self.assertEqual(
            updated["clarification_history"][0]["interpreted_answer"], "unsure"
        )
        self.assertEqual(updated["questions_used"], 1)
        self.assertNotEqual(updated["next_question"]["feature"], asked_feature)

    def test_no_is_recorded_as_explicit_absence(self):
        created = v2_api.create_session(v2_api.V2CreateSessionRequest(text=""))
        asked_feature = created["next_question"]["feature"]

        updated = v2_api.answer_session(
            created["session_id"], v2_api.V2SubmitAnswerRequest(answer="no")
        )

        self.assertEqual(updated["feature_states"][asked_feature], 0)
        self.assertEqual(updated["clarification_history"][0]["feature_state"], 0)
        self.assertIn("not a diagnosis", updated["explanation"])

    def test_empty_description_gets_a_baseline_explanation(self):
        created = v2_api.create_session(v2_api.V2CreateSessionRequest(text=""))

        self.assertIn("No clear symptom answers", created["explanation"])
        self.assertIn("starting list", created["explanation"])

    def test_provisional_prediction_is_available_with_unknown_features(self):
        created = v2_api.create_session(
            v2_api.V2CreateSessionRequest(text="I have a cough.")
        )

        result = v2_api.predict_session(created["session_id"])

        self.assertTrue(result["provisional"])
        self.assertEqual(result["evidence_status"], "known_symptom_evidence")
        self.assertEqual(len(result["differential"]), 36)
        self.assertEqual(len(DISEASE_DEFINITIONS), 36)
        self.assertTrue(all(item["display_name"] for item in result["differential"]))
        self.assertTrue(
            all(
                item["source_url"].startswith("https://medlineplus.gov/")
                for item in result["differential"]
            )
        )

    def test_invalid_answer_does_not_change_pending_question(self):
        created = v2_api.create_session(v2_api.V2CreateSessionRequest(text=""))
        session_id = created["session_id"]
        question_feature = created["next_question"]["feature"]

        with self.assertRaises(HTTPException) as raised:
            v2_api.answer_session(
                session_id, v2_api.V2SubmitAnswerRequest(answer="maybe yes")
            )

        self.assertEqual(raised.exception.status_code, 422)
        current = v2_api.get_session(session_id)
        self.assertEqual(current["next_question"]["feature"], question_feature)
        self.assertEqual(current["questions_used"], 0)

    def test_unknown_session_returns_not_found(self):
        with self.assertRaises(HTTPException) as raised:
            v2_api.get_session("missing")

        self.assertEqual(raised.exception.status_code, 404)
        self.assertEqual(raised.exception.detail["code"], "session_not_found")

    def test_session_store_delete_reports_whether_session_existed(self):
        store = v2_api.sessions
        store.put("delete-me", {"original_text": "test"})

        self.assertTrue(store.delete("delete-me"))
        self.assertFalse(store.delete("delete-me"))
        self.assertIsNone(store.get("delete-me"))

    def test_store_initialization_purges_expired_sessions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Path(temporary_directory) / "expiry.sqlite3"
            first_store = SessionStore(database)
            first_store.put("expired-session", {"original_text": "old"})

            with closing(sqlite3.connect(database)) as connection:
                connection.execute(
                    "UPDATE v2_sessions SET expires_at = ? WHERE session_id = ?",
                    ("2000-01-01T00:00:00+00:00", "expired-session"),
                )
                connection.commit()

            SessionStore(database)

            with closing(sqlite3.connect(database)) as connection:
                count = connection.execute(
                    "SELECT COUNT(*) FROM v2_sessions WHERE session_id = ?",
                    ("expired-session",),
                ).fetchone()[0]

            self.assertEqual(count, 0)

    def test_delete_session_route_returns_204_and_removes_session(self):
        created = v2_api.create_session(
            v2_api.V2CreateSessionRequest(text="test symptoms")
        )

        response = v2_api.delete_session(created["session_id"])

        self.assertEqual(response.status_code, 204)
        with self.assertRaises(HTTPException) as raised:
            v2_api.get_session(created["session_id"])
        self.assertEqual(raised.exception.status_code, 404)

    def test_delete_missing_session_returns_404(self):
        with self.assertRaises(HTTPException) as raised:
            v2_api.delete_session("missing-session")

        self.assertEqual(raised.exception.status_code, 404)
        self.assertEqual(raised.exception.detail["code"], "session_not_found")

    def test_v2_routes_are_registered_without_removing_v1_routes(self):
        schema = app_api.app.openapi()

        self.assertIn("/v2/sessions", schema["paths"])
        self.assertIn("/v2/sessions/{session_id}/answers", schema["paths"])
        self.assertIn("delete", schema["paths"]["/v2/sessions/{session_id}"])
        self.assertIn("/v2/sessions/{session_id}/predict", schema["paths"])
        self.assertNotIn("/v2/sessions/{session_id}/llm-assistance", schema["paths"])
        self.assertIn("/sessions", schema["paths"])
        self.assertIn("/sessions/{session_id}/answers", schema["paths"])
        self.assertIn("/sessions/{session_id}/predict", schema["paths"])

    def test_session_store_survives_a_new_store_instance(self):
        """A fresh store object can read a review saved by the first instance."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Path(temporary_directory) / "sessions.sqlite3"
            first_store = SessionStore(database)
            first_store.put("saved-session", {"original_text": "I have fever."})

            restarted_store = SessionStore(database)

            self.assertEqual(
                restarted_store.get("saved-session"),
                {"original_text": "I have fever."},
            )


    def test_store_connection_uses_configured_busy_timeout(self):
        store = v2_api.sessions
        with closing(store._connect()) as connection:
            busy_timeout = connection.execute("PRAGMA busy_timeout").fetchone()[0]

        self.assertEqual(busy_timeout, 5000)

    def test_get_does_not_purge_unrelated_expired_sessions(self):
        store = v2_api.sessions
        store.put("valid-session", {"original_text": "valid"})
        store.put("expired-session", {"original_text": "expired"})

        with closing(sqlite3.connect(store.database_path)) as connection:
            connection.execute(
                "UPDATE v2_sessions SET expires_at = ? WHERE session_id = ?",
                ("2000-01-01T00:00:00+00:00", "expired-session"),
            )
            connection.commit()

        self.assertEqual(
            store.get("valid-session"),
            {"original_text": "valid"},
        )

        with closing(sqlite3.connect(store.database_path)) as connection:
            expired_count = connection.execute(
                "SELECT COUNT(*) FROM v2_sessions WHERE session_id = ?",
                ("expired-session",),
            ).fetchone()[0]

        self.assertEqual(expired_count, 1)

    def test_session_update_rolls_back_when_updater_fails(self):
        store = v2_api.sessions
        original = {"items": ["original"]}
        store.put("rollback-session", original)

        def failing_update(session):
            session["items"].append("partial change")
            raise RuntimeError("simulated update failure")

        with self.assertRaisesRegex(RuntimeError, "simulated update failure"):
            store.update("rollback-session", failing_update)

        self.assertEqual(store.get("rollback-session"), original)

    def test_concurrent_answers_are_applied_without_lost_updates(self):
        created = v2_api.create_session(
            v2_api.V2CreateSessionRequest(text="")
        )
        session_id = created["session_id"]
        barrier = Barrier(2)

        def submit(answer):
            barrier.wait(timeout=5)
            return v2_api.answer_session(
                session_id,
                v2_api.V2SubmitAnswerRequest(answer=answer),
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(submit, "yes")
            second = executor.submit(submit, "no")
            first.result(timeout=15)
            second.result(timeout=15)

        final_state = v2_api.get_session(session_id)
        history = final_state["clarification_history"]
        answered_features = [entry["feature"] for entry in history]

        self.assertEqual(final_state["questions_used"], 2)
        self.assertEqual(len(history), 2)
        self.assertEqual(len(set(answered_features)), 2)
        self.assertEqual({entry["interpreted_answer"] for entry in history}, {"yes", "no"})

    def test_fourth_follow_up_answer_is_rejected_without_mutation(self):
        created = v2_api.create_session(v2_api.V2CreateSessionRequest(text=""))
        session_id = created["session_id"]

        for answer in ("yes", "no", "unsure"):
            v2_api.answer_session(
                session_id,
                v2_api.V2SubmitAnswerRequest(answer=answer),
            )

        before = v2_api.get_session(session_id)

        self.assertEqual(before["questions_used"], 3)
        self.assertEqual(len(before["clarification_history"]), 3)
        self.assertIsNone(before["next_question"])

        with self.assertRaises(HTTPException) as raised:
            v2_api.answer_session(
                session_id,
                v2_api.V2SubmitAnswerRequest(answer="yes"),
            )

        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(
            raised.exception.detail["code"],
            "question_unavailable",
        )

        after = v2_api.get_session(session_id)
        self.assertEqual(after["feature_states"], before["feature_states"])
        self.assertEqual(
            after["clarification_history"],
            before["clarification_history"],
        )
        self.assertEqual(after["questions_used"], 3)

    def test_all_unknown_prediction_reports_no_symptom_evidence(self):
        created = v2_api.create_session(v2_api.V2CreateSessionRequest(text=""))

        result = v2_api.predict_session(created["session_id"])

        self.assertTrue(result["provisional"])
        self.assertEqual(
            result["evidence_status"],
            "no_known_symptom_evidence",
        )
        self.assertEqual(len(result["differential"]), 36)

        scores = [item["score"] for item in result["differential"]]
        self.assertTrue(all(math.isfinite(score) for score in scores))
        self.assertTrue(all(score >= 0 for score in scores))
        self.assertAlmostEqual(sum(scores), 1.0, places=5)

    def test_negative_only_input_produces_valid_partial_prediction(self):
        created = v2_api.create_session(
            v2_api.V2CreateSessionRequest(text="I no longer have a cough.")
        )

        feature_states = created["feature_states"]
        self.assertEqual(feature_states["cough"], 0)
        self.assertIn(None, feature_states.values())

        result = v2_api.predict_session(created["session_id"])

        self.assertTrue(result["provisional"])
        self.assertEqual(
            result["evidence_status"],
            "known_symptom_evidence",
        )
        self.assertEqual(len(result["differential"]), 36)

        scores = [item["score"] for item in result["differential"]]
        self.assertTrue(all(math.isfinite(score) for score in scores))
        self.assertTrue(all(score >= 0 for score in scores))
        self.assertAlmostEqual(sum(scores), 1.0, places=5)

if __name__ == "__main__":
    unittest.main()

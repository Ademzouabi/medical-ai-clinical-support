"""HTTP integration tests for the V2 FastAPI routes."""

from pathlib import Path
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

import api as app_api
from v2 import api as v2_api
from v2.session_store import SessionStore


class V2HttpTests(unittest.TestCase):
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

        database = Path(self.temporary_directory.name) / "http_test_sessions.sqlite3"
        v2_api.sessions = SessionStore(database)

        self.client = TestClient(app_api.app)
        self.addCleanup(self.client.close)

    def test_create_and_retrieve_session_over_http(self):
        response = self.client.post(
            "/v2/sessions",
            json={"text": "I have a fever."},
        )

        self.assertEqual(response.status_code, 201)
        created = response.json()

        self.assertEqual(created["version"], "v2")
        self.assertEqual(created["original_text"], "I have a fever.")
        self.assertEqual(created["feature_states"]["fever"], 1)
        self.assertEqual(created["known_feature_count"], 1)
        self.assertEqual(len(created["differential"]), 3)
        self.assertIsNotNone(created["next_question"])

        session_id = created["session_id"]
        retrieved_response = self.client.get(f"/v2/sessions/{session_id}")

        self.assertEqual(retrieved_response.status_code, 200)
        self.assertEqual(retrieved_response.json(), created)

    def test_unsure_answer_is_recorded_over_http(self):
        created_response = self.client.post(
            "/v2/sessions",
            json={"text": ""},
        )
        self.assertEqual(created_response.status_code, 201)

        created = created_response.json()
        session_id = created["session_id"]
        feature = created["next_question"]["feature"]

        response = self.client.post(
            f"/v2/sessions/{session_id}/answers",
            json={"answer": "unsure"},
        )

        self.assertEqual(response.status_code, 200)
        updated = response.json()

        self.assertIsNone(updated["feature_states"][feature])
        self.assertEqual(updated["questions_used"], 1)
        self.assertEqual(
            updated["clarification_history"][0]["interpreted_answer"],
            "unsure",
        )
        self.assertNotEqual(updated["next_question"]["feature"], feature)

    def test_no_answer_is_recorded_as_explicit_absence_over_http(self):
        created_response = self.client.post(
            "/v2/sessions",
            json={"text": ""},
        )
        self.assertEqual(created_response.status_code, 201)

        created = created_response.json()
        session_id = created["session_id"]
        feature = created["next_question"]["feature"]

        response = self.client.post(
            f"/v2/sessions/{session_id}/answers",
            json={"answer": "no"},
        )

        self.assertEqual(response.status_code, 200)
        updated = response.json()

        self.assertEqual(updated["feature_states"][feature], 0)
        self.assertEqual(
            updated["clarification_history"][0]["interpreted_answer"],
            "no",
        )
        self.assertEqual(
            updated["clarification_history"][0]["feature_state"],
            0,
        )

    def test_provisional_prediction_returns_full_differential_over_http(self):
        created_response = self.client.post(
            "/v2/sessions",
            json={"text": "I have a cough."},
        )
        self.assertEqual(created_response.status_code, 201)

        session_id = created_response.json()["session_id"]
        response = self.client.post(
            f"/v2/sessions/{session_id}/predict",
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()

        self.assertEqual(result["session_id"], session_id)
        self.assertTrue(result["provisional"])
        self.assertEqual(result["evidence_status"], "known_symptom_evidence")
        self.assertEqual(len(result["differential"]), 36)
        self.assertIn("not percentages", result["score_notice"])

    def test_invalid_request_bodies_return_422_over_http(self):
        missing_text = self.client.post(
            "/v2/sessions",
            json={},
        )
        self.assertEqual(missing_text.status_code, 422)

        extra_field = self.client.post(
            "/v2/sessions",
            json={"text": "I have a fever.", "unexpected": True},
        )
        self.assertEqual(extra_field.status_code, 422)

        created_response = self.client.post(
            "/v2/sessions",
            json={"text": ""},
        )
        session_id = created_response.json()["session_id"]

        invalid_answer = self.client.post(
            f"/v2/sessions/{session_id}/answers",
            json={"answer": "maybe yes"},
        )
        self.assertEqual(invalid_answer.status_code, 422)
        self.assertEqual(
            invalid_answer.json()["detail"]["code"],
            "invalid_answer",
        )

    def test_delete_session_over_http(self):
        created = self.client.post(
            "/v2/sessions",
            json={"text": "I have a fever."},
        )
        self.assertEqual(created.status_code, 201)
        session_id = created.json()["session_id"]

        deleted = self.client.delete(f"/v2/sessions/{session_id}")

        self.assertEqual(deleted.status_code, 204)
        self.assertEqual(deleted.content, b"")
        self.assertEqual(
            self.client.get(f"/v2/sessions/{session_id}").status_code,
            404,
        )

    def test_deleting_unknown_session_returns_404_over_http(self):
        response = self.client.delete("/v2/sessions/missing-http-session")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"]["code"],
            "session_not_found",
        )

    def test_unknown_sessions_return_404_over_http(self):
        response = self.client.get("/v2/sessions/missing-http-session")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"]["code"],
            "session_not_found",
        )

        answer_response = self.client.post(
            "/v2/sessions/missing-http-session/answers",
            json={"answer": "yes"},
        )
        self.assertEqual(answer_response.status_code, 404)

        predict_response = self.client.post(
            "/v2/sessions/missing-http-session/predict",
        )
        self.assertEqual(predict_response.status_code, 404)


if __name__ == "__main__":
    unittest.main()

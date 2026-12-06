"""V2 HTTP routes for partial-input prediction and follow-up questions.

These routes have their own session store and live under ``/v2``. The existing
V1 routes and pipeline remain separate and keep their current behavior.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from .disease_definitions import DISEASE_DEFINITIONS, add_disease_definitions
from .explanation_engine import explain_ranking
from .partial_input_logistic_predictor import FEATURES, predict_partial
from .question_selector import MAX_FOLLOW_UP_QUESTIONS, select_next_question
from .session_store import SessionStore
from .terminology_matcher import extract_feature_states


router = APIRouter(prefix="/v2", tags=["V2"])
_SCORE_NOTICE = (
    "Scores order the model's matches; they are not percentages or a personal "
    "estimate of having a condition."
)


class V2CreateSessionRequest(BaseModel):
    """Clinical text used to extract the initial known V2 symptom states."""

    text: str = Field(max_length=10_000)

    model_config = ConfigDict(extra="forbid")


class V2SubmitAnswerRequest(BaseModel):
    """Answer to the one currently displayed follow-up question."""

    answer: str = Field(min_length=1, max_length=80)

    model_config = ConfigDict(extra="forbid")


# Sessions are isolated from the V1 API and stored only on this local machine.
# They expire after 24 hours; the SQLite database is excluded from version control.
sessions = SessionStore()

_ANSWER_STATES = {
    "yes": ("yes", 1),
    "y": ("yes", 1),
    "present": ("yes", 1),
    "no": ("no", 0),
    "n": ("no", 0),
    "absent": ("no", 0),
    "unsure": ("unsure", None),
    "unknown": ("unsure", None),
    "not sure": ("unsure", None),
    "i don't know": ("unsure", None),
    "dont know": ("unsure", None),
    "don't know": ("unsure", None),
}


def _session_or_404(session_id: str) -> dict[str, Any]:
    session = sessions.get(session_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "session_not_found", "message": "Unknown V2 session ID."},
        )
    return session


def _current_selection(session: dict[str, Any]) -> dict[str, object]:
    return select_next_question(
        session["feature_states"], asked_features=session["asked_features"]
    )


def _state_response(session_id: str, session: dict[str, Any]) -> dict[str, Any]:
    selection = _current_selection(session)
    known_count = sum(value is not None for value in session["feature_states"].values())
    return {
        "session_id": session_id,
        "version": "v2",
        "original_text": session["original_text"],
        "feature_states": session["feature_states"],
        "known_feature_count": known_count,
        "unknown_feature_count": len(FEATURES) - known_count,
        "evidence_status": "known_symptom_evidence" if known_count else "no_known_symptom_evidence",
        "differential": add_disease_definitions(selection["candidate_diseases"]),
        "model_scope": {
            "symptom_count": len(FEATURES),
            "condition_count": len(DISEASE_DEFINITIONS),
        },
        "explanation": explain_ranking(
            session["feature_states"], selection["candidate_diseases"]
        ),
        "next_question": selection["question"],
        "stop_reason": selection["stop_reason"],
        "clarification_history": session["clarification_history"],
        "questions_used": len(session["asked_features"]),
        "question_limit": MAX_FOLLOW_UP_QUESTIONS,
        "score_notice": _SCORE_NOTICE,
    }


@router.post("/sessions", status_code=201)
def create_session(payload: V2CreateSessionRequest) -> dict[str, Any]:
    """Start a partial-input session and return its first ranking and question."""

    session_id = str(uuid4())
    feature_states = extract_feature_states(payload.text)
    session = {
        "original_text": payload.text,
        "feature_states": feature_states,
        "asked_features": [],
        "clarification_history": [],
    }
    sessions.put(session_id, session)
    return _state_response(session_id, session)


@router.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    """Return the current V2 ranking, question, and recorded answers."""

    return _state_response(session_id, _session_or_404(session_id))


@router.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str) -> Response:
    """Delete a V2 review session from the local store."""

    if not sessions.delete(session_id):
        raise HTTPException(
            status_code=404,
            detail={"code": "session_not_found", "message": "Unknown V2 session ID."},
        )
    return Response(status_code=204)


@router.post("/sessions/{session_id}/answers")
def answer_session(
    session_id: str, payload: V2SubmitAnswerRequest
) -> dict[str, Any]:
    """Record yes/no/unsure atomically for the currently selected question."""

    def apply_answer(session: dict[str, Any]) -> None:
        selection = _current_selection(session)
        question = selection["question"]
        if question is None:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "question_unavailable",
                    "message": "There is no unanswered V2 follow-up question in this session.",
                },
            )

        answer_key = " ".join(payload.answer.casefold().strip().split())
        parsed_answer = _ANSWER_STATES.get(answer_key)
        if parsed_answer is None:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "invalid_answer",
                    "message": "Answer must clearly mean yes, no, or unsure.",
                },
            )

        answer, state = parsed_answer
        feature = question["feature"]
        session["feature_states"][feature] = state
        session["asked_features"].append(feature)
        session["clarification_history"].append(
            {
                "feature": feature,
                "question": question["text"],
                "answer": payload.answer.strip(),
                "interpreted_answer": answer,
                "feature_state": state,
            }
        )

    session = sessions.update(session_id, apply_answer)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "session_not_found", "message": "Unknown V2 session ID."},
        )

    return _state_response(session_id, session)

@router.post("/sessions/{session_id}/predict")
def predict_session(session_id: str) -> dict[str, Any]:
    """Return the current provisional ranking, even while some features are unknown."""

    session = _session_or_404(session_id)
    result = predict_partial(session["feature_states"], top_k=36)
    return {
        "session_id": session_id,
        "provisional": True,
        "evidence_status": (
            "known_symptom_evidence"
            if any(value is not None for value in session["feature_states"].values())
            else "no_known_symptom_evidence"
        ),
        "differential": add_disease_definitions(result),
        "model_scope": {
            "symptom_count": len(FEATURES),
            "condition_count": len(DISEASE_DEFINITIONS),
        },
        "explanation": explain_ranking(session["feature_states"], result),
        "score_notice": _SCORE_NOTICE,
    }



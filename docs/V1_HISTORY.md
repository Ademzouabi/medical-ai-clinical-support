# V1 Development History

## Overview

V1 was the initial implementation of the clinical decision-support project. It established the first symptom-to-condition prediction pipeline and explored terminology-based symptom matching.

V1 is retained as historical development context. V2 is the current application direction.

## V1 characteristics

- A smaller symptom feature set than V2.
- A 15-condition prediction scope.
- A terminology matcher based on exact, prefix, and keyword matching.
- Early symptom parsing that explored negation and uncertainty handling.
- Initial prediction and clarification logic.

## Transition to V2

V2 expanded the model scope to 47 symptom features and 36 configured condition classes. It introduced a partial-input representation that distinguishes unknown symptoms from explicitly absent symptoms.

V2 also introduced a React frontend, FastAPI routes under `/v2`, SQLite-backed sessions, and a deterministic explanation layer.

## Archived implementation snapshot

The file `archive/v1_search_context_snapshot.txt` preserves a historical source snapshot containing selected V1 implementation files.

This snapshot is for reference and historical traceability. It is not the active V2 implementation and should not be used as the source of truth for current application behavior.

## Current source of truth

- Current backend: `src/v2/` and the root FastAPI application in `src/api.py`.
- Current frontend: `frontend/`.
- Current model configuration: `config/v2/`.
- Current active model artifact: `models/v2/partial_input_logistic.pkl`.
- Current dataset artifacts: `data/processed/v2/`.

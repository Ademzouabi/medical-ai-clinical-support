# Clinical AI Decision-Support Prototype

A local educational clinical decision-support application that converts user-described symptoms into structured evidence, asks a limited number of follow-up questions, and produces a ranked differential for further review.

**Safety notice:** This is an educational prototype, not a diagnostic system. It does not replace a qualified healthcare professional. Model scores are ranking signals, not calibrated probabilities or an individual's likelihood of having a condition.

## Current application: V2

### Application screenshots

**Main symptom input interface**

![Clinical AI symptom input interface](docs/images/Capture%20d%27%C3%A9cran%202026-12-06%20173037.png)

**Ranked results and follow-up questions**

![Clinical AI ranked results and follow-up questions](docs/images/Capture%20d%27%C3%A9cran%202026-12-06%20173059.png)


V2 is the current application path. It combines a React frontend, a FastAPI backend, a local SQLite session store, terminology matching, and a trained Logistic Regression model.

### User workflow

1. The user describes symptoms in natural language.
2. A local terminology matcher maps recognized terms to symptom features.
3. The application can ask up to three yes/no/unsure follow-up questions.
4. The structured symptom state is updated as answers are submitted.
5. The application generates a ranked differential with deterministic explanations and MedlinePlus references where available.

The application does not send user input to an external language model or require an external AI API.

## Machine-learning model

The active V2 model is a Logistic Regression classifier with:

- 47 symptom features.
- 36 condition classes in the configured scope.
- 94 model inputs: 47 symptom values and 47 corresponding known/unknown indicators.

Each symptom is represented using two values:

- **Unknown:** symptom value `0`, known indicator `0`.
- **Explicitly absent:** symptom value `0`, known indicator `1`.
- **Present:** symptom value `1`, known indicator `1`.

This distinction allows the model to treat an unanswered symptom differently from a symptom explicitly reported as absent.

The application sorts model scores to produce a differential ranking. These scores are not calibrated clinical probabilities and must not be interpreted as percentages of disease likelihood.

The active model artifact is `models/v2/partial_input_logistic.pkl`.

V2 also uses configuration files under `config/v2/` to define and validate the feature schema, disease scope, and explanatory definitions.

## Architecture and technology

- **Frontend:** React, Vite
- **Backend:** Python, FastAPI, Uvicorn
- **Machine learning:** scikit-learn, NumPy, pandas, joblib
- **Session persistence:** SQLite
- **Testing:** pytest, FastAPI TestClient, Vitest, React Testing Library

The V2 backend routes are mounted under `/v2`. The root FastAPI application retains legacy V1 routes.

V2 sessions are stored locally in SQLite with a 24-hour expiry. Expired sessions are purged during store initialization and write operations; ordinary reads do not trigger database-wide cleanup. This is a local prototype, not a production-grade account or data-management system.

## Setup

Requirements:

- Python 3.12 or newer (Python 3.13.1 tested).
- Node.js 24.x (Node 24.16.0 tested).
- npm 11.x (npm 11.13.0 tested).
- The model artifact at `models/v2/partial_input_logistic.pkl`.

### Backend

From the repository root, create and activate a virtual environment if needed:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

Start the API from the repository root:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m uvicorn api:app --app-dir src --reload --host 127.0.0.1 --port 8000
```

The API is available at `http://127.0.0.1:8000`. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

### Frontend

Open a second terminal from the repository root:

```powershell
Set-Location frontend
npm ci
npm run dev
```

The Vite development server runs at `http://127.0.0.1:5173` and proxies `/v2` API requests to the local FastAPI server.

## Tests

Run backend tests from the repository root:

```powershell
python -m pytest -q
```

Run frontend tests:

```powershell
Set-Location frontend
npm test
```

Create a production frontend build:

```powershell
npm run build
```

## Data and evaluation

The V2 processed dataset contains 35,946 rows, 47 symptom features, and 36 condition labels.

The preparation workflow includes validation, feature-schema checks, provenance records, and group-aware train/validation/test splitting. Identical symptom vectors are kept within the same partition to reduce cross-partition leakage.

Some symptom vectors occur with multiple condition labels, reflecting ambiguity in the source data. Two condition classes are absent from the held-out test partition because the split process preserves group separation rather than forcing those classes into the test set.

The test partition has also been inspected during earlier model comparisons. Consequently, it should not be described as a completely untouched, independent final benchmark. Evaluation results should be interpreted with that limitation in mind.

Detailed dataset artifacts and split information are stored under `data/processed/v2/`.

## Limitations and safety

- The application is educational and must not be used to diagnose, treat, or rule out medical conditions.
- The model scores are not calibrated probabilities.
- Natural-language symptom matching may fail to recognize expressions, synonyms, negation, or context.
- The configured condition scope is limited and does not cover every possible cause of symptoms.
- Follow-up questions are limited to three per session.
- Session data is stored locally in SQLite as plaintext, without database encryption. Symptom descriptions are stored as entered; do not enter identifying or sensitive personal information. The API has no user authentication or session ownership and must only be exposed on the local loopback interface (127.0.0.1), never on a public or shared network.
- The local prototype does not implement user authentication, session ownership, or production-grade access controls.
- The model artifact must be trusted before loading because it is serialized using joblib.

## Repository structure

```text
config/
  v2/                 Feature schema, disease scope, definitions
data/
  processed/v2/       Processed dataset, split and provenance artifacts
docs/                 Project documentation
frontend/             React application and frontend tests
models/
  v2/                 V2 model artifacts
scripts/
  v2/                 Data preparation, training and evaluation scripts
src/
  v2/                 V2 API, predictor, matching and session logic
tests/                Backend and API tests
```

## Historical development

The project initially developed a V1 clinical-support pipeline with a smaller feature set and a different application architecture. V2 is the current application direction.

Historical V1 implementation details are documented in [docs/V1_HISTORY.md](docs/V1_HISTORY.md). The archived search-context snapshot is retained separately.

## Future improvements

- More rigorous evaluation on a genuinely untouched external dataset.
- Calibration and uncertainty analysis, if appropriate for the intended use.
- Improved terminology coverage and explicit negation handling.
- Better session lifecycle and privacy controls.
- Broader automated integration and robustness testing.


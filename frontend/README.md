# V2 React frontend

This small React page talks to the V2 FastAPI session routes. It is an educational prototype, not a medical product.

## Run it locally

Open two PowerShell windows from the project root.

In the first window, start the API:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv-1\Scripts\python.exe -m uvicorn api:app --app-dir src --reload --host 127.0.0.1 --port 8000
```

In the second window, install the frontend packages once and start Vite:

```powershell
cd frontend
npm install
npm run dev
```

Open the address printed by Vite, usually `http://127.0.0.1:5173`.

The Vite development server forwards `/v2` requests to FastAPI at `127.0.0.1:8000`; see `vite.config.js`.

## How the files fit together

- `index.html` provides the browser page and the React mounting point.
- `src/main.jsx` starts React and loads the styles.
- `src/App.jsx` owns the page state and calls the V2 session, answer, and prediction routes.
- `src/styles.css` controls layout, colors, mobile sizing, and keyboard-focus styles.
- `vite.config.js` runs the local development server and forwards API calls.

The answer buttons send exactly `yes`, `no`, or `unsure`. The backend stores `unsure` as `null`, preserves an explicit `no` as `0`, and returns the next selected question.

Each review includes a local explanation generated from fixed templates and the project symptom glossary. It runs inside FastAPI, requires no API key or network request, and does not change the ML feature states or ranking.

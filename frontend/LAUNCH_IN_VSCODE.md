# Launch the React frontend in VS Code

Open `C:\project medical model` in VS Code.

Open two VS Code terminals.

## Terminal 1 — FastAPI backend

```powershell
cd "C:\project medical model"
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\Activate.ps1
python -m uvicorn api:app --app-dir src --reload --host 127.0.0.1 --port 8000
```

Backend address:

```text
http://127.0.0.1:8000
```

## Terminal 2 — React frontend

```powershell
cd "C:\project medical model\frontend"
npm run dev
```

Frontend address:

```text
http://127.0.0.1:5173
```

Open this address in your browser:

```text
http://127.0.0.1:5173
```

## First time only

```powershell
cd "C:\project medical model\frontend"
npm ci
```

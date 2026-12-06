# V2 React Frontend

This React frontend provides the browser interface for the V2 clinical decision-support prototype. It is an educational project, not a medical product.

## Prerequisites

- Node.js and npm.
- The FastAPI backend running locally. Follow the backend setup instructions in the [root README](../README.md).

## Install and run

From the repository root:

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`.

The Vite development server forwards requests under `/v2` to `http://127.0.0.1:8000`. Start the backend separately before using the application.

## Tests and production build

Run these commands from `frontend/`:

```powershell
npm test
npm run build
```

To preview the production build locally:

```powershell
npm run preview
```

## Project files

- `src/App.jsx`: application interface and frontend state.
- `src/main.jsx`: React entry point.
- `src/styles.css`: application styles.
- `vite.config.js`: Vite configuration, test environment, and development API proxy.

## VS Code

For terminal-by-terminal launch instructions, see [Launch the frontend in VS Code](LAUNCH_IN_VSCODE.md).

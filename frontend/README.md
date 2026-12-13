# TTS-BIRD Frontend

Dark-first React/Vite interface for the confidence-gated TTS-BIRD Text-to-SQL system.

## Start the backend

From the repository root:

```powershell
$env:PYTHONPATH="src"
python run_api.py
```

The API listens at `http://127.0.0.1:8000`.

## Start the frontend

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

## Environment

Set `GROQ_API_KEY` in the backend environment to enable actual LLM judger, SQL generation, DAG decomposition, and refinement.

```powershell
$env:GROQ_API_KEY="your-key"
```

Without this variable, Live Backend mode still runs the actual confidence-gated schema pruner and returns an explicit DecoSearch unavailable result. Simulated Demo mode is a clearly labelled UI-only preview and never represents actual database execution.

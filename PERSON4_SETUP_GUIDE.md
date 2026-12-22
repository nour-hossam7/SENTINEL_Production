# Person 4 Setup & Run Guide (Windows PowerShell)

## 1. Install Dependencies
From `C:\samawork\uni\nlp\project-nlp-cv\SENTINEL_Production`:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-backend.txt -r requirements-test.txt -r requirements-frontend.txt
Copy-Item .env.example .env
```

## 2. Terminal 1 — Start Person 3 FastAPI Backend
```powershell
$env:SENTINEL_ENV = "development"
$env:SENTINEL_DATABASE_URL = "sqlite:///./live_output/sentinel_dev.sqlite3"
$env:SENTINEL_JWT_SECRET_KEY = "replace-with-a-32-plus-character-local-dev-secret-key"
$env:SENTINEL_VMS_ADAPTER = "mock"
.\.venv\Scripts\alembic.exe -c backend/alembic.ini upgrade head
$env:SENTINEL_BOOTSTRAP_ADMIN_USERNAME = "dev_admin"
$env:SENTINEL_BOOTSTRAP_ADMIN_EMAIL = "dev_admin@sentinel.example.com"
$env:SENTINEL_BOOTSTRAP_ADMIN_PASSWORD = "DevAdminPass123!"
.\.venv\Scripts\python.exe -m backend.app.db.bootstrap_dev
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000
```

## 3. Terminal 2 — Start Person 4 Operations Dashboard & Bilingual AI Assistant
```powershell
$env:SENTINEL_API_BASE_URL = "http://127.0.0.1:8000/api/v1"
# Optional local Ollama LLM (loopback-only):
$env:SENTINEL_LLM_URL = "http://127.0.0.1:11434/api/generate"
$env:SENTINEL_LLM_MODEL = "qwen3:4b"
.\.venv\Scripts\streamlit.exe run frontend/dashboard.py --server.address 127.0.0.1 --server.port 8501
```
Open `http://127.0.0.1:8501` and sign in with `dev_admin` / `DevAdminPass123!`.

## 4. Run Automated Tests & Bilingual AI Evaluation
```powershell
# All 4 Persons automated test suite
$env:PYTHONDONTWRITEBYTECODE = "1"
.\.venv\Scripts\python.exe -B -m pytest -v -p no:cacheprovider --basetemp (Join-Path $env:TEMP "sentinel_all4_final") tests backend/tests

# 240-question Bilingual AI Evaluation + Live Ollama comparison
.\.venv\Scripts\python.exe -B tools\person4_ai_evaluation.py --ollama-model qwen3:4b
```

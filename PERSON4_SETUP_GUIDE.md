# Person 4 setup (Windows PowerShell)
```powershell
Expand-Archive .\SENTINEL_Person4_Complete_Implementation.zip -DestinationPath .
cd .\SENTINEL_Production-feature-person-3-backend-security
code .
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-backend.txt -r requirements-test.txt -r requirements-frontend.txt
Copy-Item .env.example .env   # then set the values in section 2 of docs\handover\PERSON_4_BACKEND_HANDOVER.md
```
The backend imports OpenCV, so requirements.txt is needed too.

## Backend terminal
```powershell
.\.venv\Scripts\Activate.ps1
alembic -c backend/alembic.ini upgrade head
$env:SENTINEL_BOOTSTRAP_ADMIN_USERNAME="dev_admin"
$env:SENTINEL_BOOTSTRAP_ADMIN_EMAIL="dev_admin@sentinel.example.com"
$env:SENTINEL_BOOTSTRAP_ADMIN_PASSWORD=Read-Host "Choose a dev password"
python -m backend.app.db.bootstrap_dev
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
## Frontend terminal
```powershell
.\.venv\Scripts\Activate.ps1
# optional: $env:SENTINEL_API_BASE_URL="http://127.0.0.1:8000/api/v1"
# optional local Ollama: $env:SENTINEL_LLM_URL="http://127.0.0.1:11434/api/generate"; $env:SENTINEL_LLM_MODEL="<installed model>"
streamlit run frontend/dashboard.py --server.address 127.0.0.1
```
Open http://localhost:8501.

## Tests
```powershell
python -m pytest tests/test_person4_frontend.py backend/tests
python -m pytest
```

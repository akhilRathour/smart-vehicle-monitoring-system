@echo off
rem Starts the database, API and dashboard in Docker, then runs the GPU pipeline on the archive_gate camera.
rem Needs: Docker Desktop running, and the .venv from the README (python -m venv / uv venv + pip install).
setlocal
cd /d "%~dp0.."
set PY=.venv\Scripts\python.exe

if not exist %PY% (
    echo No .venv found. Set up the Python environment first, see README.md.
    exit /b 1
)
if not exist .env (
    echo Creating .env with random passwords...
    %PY% -c "import secrets; open('.env','w').write(''.join(f'{k}={secrets.token_urlsafe(n)}\n' for k,n in [('POSTGRES_PASSWORD',18),('JWT_SECRET',32),('ADMIN_PASSWORD',9),('VIEWER_PASSWORD',9)]))"
)

echo [1/4] Starting database, API and dashboard...
docker compose up -d --build
if errorlevel 1 (
    echo docker compose failed. Is Docker Desktop running?
    exit /b 1
)

echo [2/4] Waiting for the API...
set /a tries=0
:wait
curl -s -f http://localhost:8000/health >nul 2>&1
if not errorlevel 1 goto ready
set /a tries+=1
if %tries% geq 60 (
    echo The API did not start. See: docker compose logs api
    exit /b 1
)
timeout /t 2 /nobreak >nul
goto wait
:ready

echo [3/4] Importing events logged while the database was down (safe to repeat)...
if exist data\events.jsonl %PY% -m db.import_jsonl

echo.
echo   Dashboard  http://localhost:8501
echo   API docs   http://localhost:8000/docs
echo   Logins     admin / viewer, passwords in .env
echo.
start "" http://localhost:8501

echo [4/4] Running the pipeline on archive_gate (press q in the video window to stop)...
%PY% -m pipeline.run --camera archive_gate --show
echo.
echo Pipeline finished. The dashboard keeps running; stop everything with: docker compose down
endlocal

@echo off
setlocal

rem Resolve backend directory portably from this script location (%~dp0 = backend\scripts\).
for %%I in ("%~dp0..") do set "BACKEND_DIR=%%~fI"
cd /d "%BACKEND_DIR%" || exit /b 1

rem Final held-out benchmark parameters.
set "SPLIT=test"
set "OUT_DIR=eval/results/test_final"
set "OUT_DIR_WIN=eval\results\test_final"
set "RUN_TAG=test_final_v1"
set "DB_PATH=../data/test_final.db"
set "DB_PATH_WIN=..\data\test_final.db"
set "LOG_FILE=..\eval_logs\test_final_v1_console.log"

rem Preflight 1: Verify backend virtualenv Python exists.
if not exist ".venv\Scripts\python.exe" (
    echo [PREFLIGHT FAILED] Missing virtualenv Python at %BACKEND_DIR%\.venv\Scripts\python.exe
    exit /b 1
)

rem Preflight 2: Refuse to overwrite or reuse an existing output directory.
if exist "%OUT_DIR_WIN%" (
    echo [PREFLIGHT FAILED] Output directory %OUT_DIR_WIN% already exists - refusing to overwrite.
    exit /b 1
)

rem Preflight 3: Refuse to overwrite or append to an existing SQLite database.
if exist "%DB_PATH_WIN%" (
    echo [PREFLIGHT FAILED] Dedicated database %DB_PATH_WIN% already exists - refusing to overwrite.
    exit /b 1
)

rem Preflight 4: Refuse to overwrite an existing console log file.
if exist "%LOG_FILE%" (
    echo [PREFLIGHT FAILED] Console log %LOG_FILE% already exists - refusing to overwrite.
    exit /b 1
)

rem Preflight 5: Verify local Ollama HTTP endpoint responds before launching.
curl.exe -fsS --max-time 5 http://127.0.0.1:11434/api/tags >nul 2>&1
if errorlevel 1 (
    echo [PREFLIGHT FAILED] Ollama endpoint http://127.0.0.1:11434 did not respond.
    exit /b 1
)

rem Print resolved run parameters cleanly before execution.
echo ============================================================
echo NeuroRoute Final Held-Out Benchmark
echo   Split         : %SPLIT%
echo   Output Dir    : %OUT_DIR% (%BACKEND_DIR%\%OUT_DIR_WIN%)
echo   Database Path : %DB_PATH% (repo data\test_final.db)
echo   Run Tag       : %RUN_TAG%
echo   Console Log   : %LOG_FILE%
echo ============================================================

if not exist "..\eval_logs" mkdir "..\eval_logs"
if not exist "..\eval_logs\" (
    echo [PREFLIGHT FAILED] Could not create or access the eval_logs directory.
    exit /b 1
)

rem Execute full 4-pipeline held-out evaluation and capture unbuffered console logs.
.venv\Scripts\python.exe -u scripts\run_benchmark.py --split %SPLIT% --output-dir %OUT_DIR% --run-tag %RUN_TAG% --db-path %DB_PATH% --pipelines always_small always_large fixed_rag neuroroute_rules > "%LOG_FILE%" 2>&1
set "RUN_EXIT=%ERRORLEVEL%"

echo Finished with exit code %RUN_EXIT%
exit /b %RUN_EXIT%

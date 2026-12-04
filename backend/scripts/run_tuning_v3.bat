@echo off
rem Resolve backend directory portably from this script location (%~dp0 = backend\scripts\).
for %%I in ("%~dp0..") do set "BACKEND_DIR=%%~fI"
cd /d "%BACKEND_DIR%"
if exist eval\results\tuning_v3 (echo tuning_v3 output exists - refusing to overwrite & exit /b 1)
if not exist ..\eval_logs mkdir ..\eval_logs
.venv\Scripts\python.exe -u scripts\run_benchmark.py --split tuning --output-dir eval/results/tuning_v3 --run-tag tuning_v3 --db-path ../data/tuning_v3.db --pipelines always_small always_large fixed_rag neuroroute_rules > ..\eval_logs\tuning_v3_console.log 2>&1
echo Finished with exit code %ERRORLEVEL%
pause

@echo off
rem Resolve backend directory portably from this script location (%~dp0 = backend\scripts\).
for %%I in ("%~dp0..") do set "BACKEND_DIR=%%~fI"
cd /d "%BACKEND_DIR%"
if exist eval\results\diag_1item (echo diag_1item output exists - refusing to overwrite & exit /b 1)
if exist eval\results\smoke_v2 (echo smoke_v2 output exists - refusing to overwrite & exit /b 1)
.venv\Scripts\python.exe scripts\run_benchmark.py --split tuning --max-items 1 --output-dir eval/results/diag_1item --run-tag diag_1item --db-path ../data/diag_1item.db --pipelines always_small
if errorlevel 1 (echo 1-item run FAILED & pause & exit /b 1)
.venv\Scripts\python.exe scripts\run_benchmark.py --split tuning --max-items 5 --output-dir eval/results/smoke_v2 --run-tag smoke_v2 --db-path ../data/smoke_v2.db --pipelines always_small always_large fixed_rag neuroroute_rules
echo Finished with exit code %ERRORLEVEL%
pause

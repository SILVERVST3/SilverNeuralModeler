@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Run instalar.bat first.
 pause
 exit /b 1
)
.venv\Scripts\python.exe benchmark.py --output benchmark_result.json %*
set rc=%errorlevel%
echo Exit code: %rc%. See benchmark_result.json if generated.
pause
exit /b %rc%

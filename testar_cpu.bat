@echo off
setlocal
cd /d "%~dp0"
.venv-cpu\Scripts\python.exe benchmark.py --backend cpu --output benchmark_cpu.json %*
set rc=%errorlevel%
echo Exit code: %rc%.
pause
exit /b %rc%

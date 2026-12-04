@echo off
setlocal
cd /d "%~dp0"
py -3.10 -m venv .venv-cpu
if errorlevel 1 goto fail
.venv-cpu\Scripts\python.exe -m pip install "numpy<2" "torch==2.3.1" --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
if errorlevel 1 goto fail
echo CPU environment ready. Run testar_cpu.bat.
pause
exit /b 0
:fail
echo CPU installation failed. Check the error above.
pause
exit /b 1

@echo off
setlocal
cd /d "%~dp0"
py -3.10 -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install "numpy<2" "torch-directml==0.2.5.dev240914"
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip check
if errorlevel 1 goto fail
echo Installation complete. Run testar.bat.
pause
exit /b 0
:fail
echo Installation failed. Check Python 3.10 x64, internet connection and error above.
pause
exit /b 1

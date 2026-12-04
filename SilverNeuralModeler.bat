@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Execute instalar.bat e instalar_gui.bat.
 pause
 exit /b 1
)
.venv\Scripts\python.exe silver_gui.py
if errorlevel 1 pause

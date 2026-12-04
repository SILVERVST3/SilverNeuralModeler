@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Execute instalar.bat e instalar_etapa2.bat.
 pause
 exit /b 1
)
.venv\Scripts\python.exe train_audio.py %*
set rc=%errorlevel%
exit /b %rc%

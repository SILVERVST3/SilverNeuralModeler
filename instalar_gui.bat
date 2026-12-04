@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Execute instalar.bat primeiro.
 pause
 exit /b 1
)
.venv\Scripts\python.exe -m pip install -r requirements-audio.txt -r requirements-gui.txt
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip check
if errorlevel 1 goto fail
echo Interface instalada. Execute SilverNeuralModeler.bat.
pause
exit /b 0
:fail
echo Falha na instalacao. Consulte o erro acima.
pause
exit /b 1

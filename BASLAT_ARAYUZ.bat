@echo off
setlocal
cd /d "%~dp0"
echo Starting SENTINEL Military Object Detection Console at http://127.0.0.1:8000 ...
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8000"
python scripts/server.py --host 127.0.0.1 --port 8000
pause

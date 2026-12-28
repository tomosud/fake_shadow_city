@echo off
cd /d "%~dp0"
where python >nul 2>nul || (echo Python 3 is required to run the local server. & pause & exit /b 1)
start "" http://127.0.0.1:8790/
python server.py 8790
pause

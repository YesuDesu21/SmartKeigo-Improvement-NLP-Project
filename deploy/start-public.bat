@echo off
rem Puts the Keigo Master app online through a free Cloudflare quick tunnel.
setlocal
cd /d "%~dp0.."

set "CF=cloudflared"
where cloudflared >nul 2>nul
if errorlevel 1 set "CF=C:\Program Files (x86)\cloudflared\cloudflared.exe"

if not exist "venv\Scripts\python.exe" (
  echo venv\Scripts\python.exe was not found. Create the virtual environment first.
  pause
  exit /b 1
)

if exist "deploy\tunnel.log" del "deploy\tunnel.log"

echo Starting the app...
start "Keigo Master - app" cmd /k venv\Scripts\python.exe -m streamlit run my-agent-app/app.py --server.port 8501 --server.headless true

echo Waiting 15 seconds for it to come up...
ping -n 16 127.0.0.1 >nul

echo Starting the Cloudflare tunnel. The public link appears in its window.
start "Keigo Master - tunnel" cmd /k ""%CF%" tunnel --url http://localhost:8501 --logfile deploy\tunnel.log"
endlocal

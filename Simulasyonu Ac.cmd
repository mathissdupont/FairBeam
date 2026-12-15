@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Once Kurulum.cmd dosyasini calistirin.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" main.py gui --bundle outputs/simulation
if errorlevel 1 pause

@echo off
cd /d %~dp0
if not exist .venv\Scripts\python.exe (
  echo Create the virtual environment and install requirements first.
  echo py -3.11 -m venv .venv
  echo .venv\Scripts\activate.bat
  echo pip install -r requirements.txt
  pause
  exit /b 1
)
.venv\Scripts\python.exe main.py

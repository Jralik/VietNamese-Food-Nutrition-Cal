@echo off
rem ──────────────────────────────────────────────────────────────────────────
rem  FoodDetector-2 V3 — Streamlit launcher
rem  - Uses THIS project's .venv python explicitly when present; otherwise
rem    falls back to python on PATH.
rem  - The app runs headless (see .streamlit/config.toml); the browser is
rem    opened separately after the server has had time to start.
rem ──────────────────────────────────────────────────────────────────────────
cd /d "%~dp0"

set "PY_BIN=python"
if exist ".venv\Scripts\python.exe" set "PY_BIN=.venv\Scripts\python.exe"

echo Dang khoi dong FoodDetector — trinh duyet se mo http://localhost:8501 sau ~15 giay...
start "" /min cmd /c "timeout /t 15 /nobreak >nul & start "" http://localhost:8501"

"%PY_BIN%" -m streamlit run main.py

pause

@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
uv run --locked python -m experiments.lab --port 0 --open
if errorlevel 1 pause

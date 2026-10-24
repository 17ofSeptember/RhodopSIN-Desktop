@echo off
REM Launch the RhodopSIN desktop application (pass CLI arguments to use the command-line interface)
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe -m rhodopsin %*
) else (
    python -m rhodopsin %*
)

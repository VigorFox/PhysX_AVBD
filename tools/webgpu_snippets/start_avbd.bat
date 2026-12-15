@echo off
cd /d "%~dp0"
python serve.py --open --solver avbd
if errorlevel 1 pause

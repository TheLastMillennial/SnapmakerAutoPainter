@echo off
cd /d "%~dp0"
python AutoPainterUI.py
if errorlevel 1 pause

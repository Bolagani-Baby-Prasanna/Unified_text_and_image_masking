@echo off
title LayoutLMv3 Studio - Offline Document Intelligence
cd /d "%~dp0"

set "PYTHON_EXE=C:\Users\HOME\anaconda3\envs\layoutlm\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Conda environment 'layoutlm' not found at %PYTHON_EXE%.
    echo Falling back to system python...
    set "PYTHON_EXE=python"
)

echo ========================================================
echo   LayoutLMv3 Studio (Offline Document Intelligence)
echo   Open in browser: http://localhost:8000
echo ========================================================
"%PYTHON_EXE%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
pause

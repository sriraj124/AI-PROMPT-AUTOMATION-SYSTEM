@echo off
setlocal EnableExtensions
cd /d "%~dp0"

title Project 1 - AI Prompt Automation Studio

set "PORT=5001"
set "APP_URL=http://127.0.0.1:%PORT%/"
set "PYTHON_EXE="

:: 1. Prefer the shared hackathon-suite virtual environment, then local .venv, then PATH
if exist "..\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=..\.venv\Scripts\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_EXE=python"
    )
)

if "%PYTHON_EXE%"=="" (
    echo [ERROR] Python virtual environment not found.
    echo Expected: "%~dp0..\.venv\Scripts\python.exe"
    echo Create the virtual environment and install dependencies from requirements.txt.
    echo.
    pause
    exit /b 1
)

:: 2. Verify required Python dependencies are installed
"%PYTHON_EXE%" -c "import flask, dotenv, langchain, langchain_core, langchain_google_genai" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Required Python packages are missing in: %PYTHON_EXE%
    echo Install them by running:
    echo   "%PYTHON_EXE%" -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

:: 3. Prevent starting duplicate backend instances if port 5001 is already active
"%PYTHON_EXE%" -c "import socket, sys; s=socket.socket(); s.settimeout(0.5); rc=s.connect_ex(('127.0.0.1', %PORT%)); s.close(); sys.exit(0 if rc==0 else 1)" >nul 2>&1
if not errorlevel 1 (
    echo Project 1 backend is already running at %APP_URL%
    echo Opening your browser without starting a duplicate server...
    start "" "%APP_URL%"
    exit /b 0
)

:: 4. Check API key readiness and warn clearly if missing (still launches UI)
"%PYTHON_EXE%" -c "import sys; sys.path.insert(0, '..'); from project1_prompt_automation.gemini_service import get_gemini_status; sys.exit(0 if get_gemini_status()['configured'] else 1)" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] GOOGLE_API_KEY is not configured yet.
    echo Add your real key to:
    echo   "%~dp0..\.env"   ^(or "%~dp0.env"^)
    echo Example line:
    echo   GOOGLE_API_KEY=your_actual_gemini_api_key
    echo.
    echo Opening the studio anyway so you can inspect the interface...
    echo.
)

:: 5. Start Flask backend in foreground and open default browser automatically
"%PYTHON_EXE%" app.py --open-browser
if errorlevel 1 (
    echo.
    echo [ERROR] The backend exited unexpectedly.
    pause
    exit /b 1
)

endlocal

@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "PYTHON=%PROJECT_ROOT%.venv\Scripts\python.exe"
set "RECEIPT=%PROJECT_ROOT%installation.json"

if not exist "%PYTHON%" (
    echo whistle: virtual environment not found: "%PYTHON%" 1>&2
    exit /b 1
)

"%PYTHON%" -m whistle run --receipt "%RECEIPT%" --hotkey "<ctrl>+<space>" --mode hold %*
set "EXIT_CODE=%ERRORLEVEL%"
endlocal & exit /b %EXIT_CODE%

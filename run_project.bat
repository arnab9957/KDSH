@echo off
setlocal
echo ==========================================================
echo   Narrative Consistency Reasoning System - Auto Runner
echo ==========================================================

REM Check if .env exists
if not exist .env (
    echo [ERROR] .env file not found!
    echo.
    echo Please create a file named .env in this directory with your API key:
    echo GEMINI_API_KEY=your_key_here
    echo.
    pause
    exit /b 1
)

REM Check if Docker is running
docker info >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Docker is not running or not installed.
    echo Please start Docker Desktop and try again.
    pause
    exit /b 1
)

echo [INFO] Environment check passed.
echo [INFO] Starting pipeline build and execution...
echo.

REM Run the Docker Compose pipeline
docker-compose up --build

echo.
echo ==========================================================
echo   Process Complete.
echo   Check results/submission.csv for results.
echo ==========================================================
pause

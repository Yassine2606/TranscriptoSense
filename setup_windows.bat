@echo off
REM TranscriptoSense Setup Script for Windows
REM This script will set up the development environment

echo ============================================
echo TranscriptoSense Setup Script
echo ============================================
echo.

REM Check Python version
python --version 2>nul
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    exit /b 1
)

REM Create virtual environment
echo Creating virtual environment...
if not exist "venv" (
    python -m venv venv
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install dependencies
echo Installing dependencies...
pip install -r requirements.txt

REM Check for CUDA
echo.
echo Checking for CUDA support...
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

REM Download spaCy models
echo.
echo Downloading spaCy French model...
python -m spacy download fr_core_news_lg

REM Download NLTK data
echo.
echo Downloading NLTK data...
python -c "import nltk; nltk.download('stopwords', quiet=True); nltk.download('punkt', quiet=True)"

REM Create necessary directories
echo.
echo Creating directories...
if not exist "temp" mkdir temp
if not exist "results" mkdir results
if not exist "models" mkdir models

echo.
echo ============================================
echo Setup Complete!
echo ============================================
echo.
echo To start the API server:
echo   python run_server.py
echo.
echo To start the UI:
echo   python run_ui.py
echo.
echo For development:
echo   pytest tests/ -v
echo.
pause

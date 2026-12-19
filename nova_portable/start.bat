@echo off
echo ========================================
echo   Nova Portable - Qwen Coder 1.5B
echo ========================================
echo.

if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
)

call .venv\Scripts\activate.bat

echo Installing dependencies (first run only)...
pip install -q torch transformers huggingface_hub safetensors pyyaml

echo.
echo Starting Nova...
python scripts/chat.py

pause

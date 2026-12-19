#!/bin/bash
echo "========================================"
echo "  Nova Portable - Qwen Coder 1.5B"
echo "========================================"
echo

if [ ! -d .venv ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

source .venv/bin/activate

echo "Installing dependencies (first run only)..."
pip install -q torch transformers huggingface_hub safetensors pyyaml

echo
echo "Starting Nova..."
python scripts/chat.py

# Nova Portable - Qwen Coder 1.5B

## Quick Start

### Windows
Double-click start.bat

### Linux / macOS
./start.sh

## Requirements
- Python 3.10+
- 4GB RAM
- Internet (first run only)

## First Run
The script will:
1. Create virtual environment
2. Install dependencies (~1GB)
3. Load model (~3GB RAM)
4. Start chat

## Manual Usage

Activate venv:
- Windows: .venv\Scriptsctivate
- Linux: source .venv/bin/activate

Run chat:
python scripts/chat.py

## Contents
- novacore/ - Nova architecture
- configs/ - Model configs
- scripts/ - Utilities + chat
- checkpoints/nova_qwen/ - Weights (1.54B)

## Notes
- Total size: ~3GB
- Works on CPU (no GPU needed)
- First run downloads ~1GB

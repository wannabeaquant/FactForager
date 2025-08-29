# Activate the project's virtualenv (PowerShell) and run roberta.py
if (-Not (Test-Path -Path ".venv\Scripts\Activate.ps1")) {
    Write-Error "Virtualenv activation script not found at .venv\Scripts\Activate.ps1. Create or update your venv and rerun."
    exit 1
}

# Source the activation script for this PowerShell session
. .\.venv\Scripts\Activate.ps1

# Run the script using the venv python
python roberta.py

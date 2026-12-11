@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE

set "PY_EXE="
for %%P in (
    "%USERPROFILE%\anaconda3\python.exe"
    "%USERPROFILE%\miniconda3\python.exe"
    "C:\ProgramData\anaconda3\python.exe"
    "C:\Anaconda3\python.exe"
) do (
    if not defined PY_EXE if exist "%%~P" (
        "%%~P" -c "import torch_geometric, rdkit" >nul 2>&1
        if !errorlevel! equ 0 (
            set "PY_EXE=%%~P"
            set "PATH=%%~dpP;%%~dpPLibrary\bin;%%~dpPScripts;!PATH!"
        )
    )
)

if not defined PY_EXE (
    python -c "import torch_geometric, rdkit" >nul 2>&1
    if !errorlevel! equ 0 set "PY_EXE=python"
)

if not defined PY_EXE (
    echo [ERROR] No Python environment with torch_geometric and rdkit was found.
    echo Please install dependencies first: pip install -r requirements-app.txt
    pause
    exit /b 1
)

echo ==================================================================
echo   NeuroMix-DL: Interactive SMILES Neurotoxicity ^& Mixture Server
echo ==================================================================
echo Using Python: !PY_EXE!
echo Starting local server on http://127.0.0.1:7860 ...
start "" "http://127.0.0.1:7860"
"!PY_EXE!" app/app.py --host 127.0.0.1 --port 7860
pause

@echo off
rem Meme chose que la commande "parler-claude" : a lancer depuis le dossier du projet,
rem ou en glissant le dossier du projet sur ce fichier.
setlocal
set "RACINE=%~dp0"
set "PYTHONPATH=%RACINE:~0,-1%"
set PYTHONUTF8=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
if not "%~1"=="" if exist "%~1\" (
    cd /d "%~1"
    shift
)
"%RACINE%.venv\Scripts\python.exe" -m claude_voix %1 %2 %3 %4 %5
if errorlevel 1 pause

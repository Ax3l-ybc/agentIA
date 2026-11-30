@echo off
setlocal
cd /d "%~dp0"
set "RACINE=%~dp0"
set "RACINE=%RACINE:~0,-1%"
title Installation - Parler a Claude Code

echo ==========================================================
echo    Installation de "Parler a Claude Code"
echo    (a faire une seule fois, comptez 5 a 15 minutes)
echo ==========================================================
echo.

rem ---- 0. Claude Code doit deja etre installe ----
where claude >nul 2>nul
if errorlevel 1 if not exist "%USERPROFILE%\.local\bin\claude.exe" (
    echo ATTENTION : Claude Code est introuvable sur ce PC.
    echo Installez-le d'abord ^(voir le README^), puis relancez installer.bat.
    echo.
)

rem ---- 1. Outil "uv" (installe Python automatiquement) ----
where uv >nul 2>nul
if not errorlevel 1 goto uv_ok
echo [1/4] Installation de l'outil uv...
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
    echo.
    echo ERREUR : l'outil uv n'a pas pu etre installe.
    echo Verifiez votre connexion internet puis relancez installer.bat.
    pause
    exit /b 1
)
:uv_ok
echo [1/4] Outil uv : OK

rem ---- 2. Python 3.12 dans un dossier .venv ----
echo [2/4] Preparation de Python...
if not exist ".venv\Scripts\python.exe" (
    uv venv .venv --python 3.12
    if errorlevel 1 goto erreur
)

rem ---- 3. Bibliotheques (Gradbot, Whisper, Phonon, son) ----
echo [3/4] Telechargement des bibliotheques...
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if errorlevel 1 goto erreur

rem ---- 4. L'ecoute (Whisper) et la voix (Phonon) ----
echo [4/4] Telechargement de l'ecoute et de la voix...
set PYTHONUTF8=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
".venv\Scripts\python.exe" -m claude_voix.telecharger
if errorlevel 2 goto voix_manquante
if errorlevel 1 goto erreur

rem ---- La commande "parler-claude", utilisable dans n'importe quel dossier ----
set "COMMANDE=%LOCALAPPDATA%\Microsoft\WindowsApps\parler-claude.cmd"
rem (ligne par ligne, pour supporter les parentheses dans le chemin du dossier)
> "%COMMANDE%" echo @echo off
>> "%COMMANDE%" echo set "PYTHONPATH=%RACINE%"
>> "%COMMANDE%" echo set PYTHONUTF8=1
>> "%COMMANDE%" echo set HF_HUB_DISABLE_SYMLINKS_WARNING=1
>> "%COMMANDE%" echo "%RACINE%\.venv\Scripts\python.exe" -m claude_voix %%*
if not exist "%COMMANDE%" (
    echo ATTENTION : la commande parler-claude n'a pas pu etre creee.
    echo Utilisez parler-claude.bat dans ce dossier a la place.
)

echo.
echo ==========================================================
echo    Installation terminee !
echo    Dans PowerShell, allez dans le dossier de votre projet
echo    (cd C:\chemin\du\projet) puis tapez :  parler-claude
echo ==========================================================
pause
exit /b 0

:voix_manquante
echo.
echo Tout est installe SAUF la voix Phonon : suivez les explications ci-dessus,
echo puis relancez installer.bat.
pause
exit /b 1

:erreur
echo.
echo ERREUR pendant l'installation. Verifiez votre connexion internet
echo puis relancez installer.bat (il reprendra la ou il s'est arrete).
pause
exit /b 1

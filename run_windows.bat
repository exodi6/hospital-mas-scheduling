@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
title CPCS683 Team 4
if not exist "hms\agents.py" (
  echo Please extract the whole ZIP first, then run this file from the extracted folder.
  pause
  exit /b 1
)
set "PY="
py -3 -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>nul && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH". Then run this file again.
  pause
  exit /b 1
)
if not exist ".venv\installed.txt" (
  echo First run: installing the packages. This needs internet and can take 5-20 minutes on slow internet...
  %PY% -m venv .venv || goto fail
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || goto fail
  echo ok> ".venv\installed.txt"
)
set "VPY=.venv\Scripts\python.exe"
:menu
echo.
echo  1 = Demo: one case in the three systems (no API key)
echo  2 = Run the tests
echo  3 = Make the result tables and figures again
echo  4 = Replay all 576 runs from the saved responses (no API key)
echo  5 = Exit
set "CH=5"
set /p "CH=Choose 1-5: "
if "%CH%"=="1" goto demo
if "%CH%"=="2" "%VPY%" -m pytest -q
if "%CH%"=="3" "%VPY%" analyze.py
if "%CH%"=="4" goto replay
if "%CH%"=="5" exit /b 0
goto menu
:demo
set "CASE=H04"
set /p "CASE=Case (T01-T06, H01-H08, D01-D06, I01-I04) [H04]: "
"%VPY%" demo.py --case %CASE% --offline
goto menu
:replay
set HMS_OFFLINE=1
"%VPY%" run_experiments.py --all --force
set HMS_OFFLINE=
goto menu
:fail
echo Installation failed. Check the internet connection and run this file again.
pause
exit /b 1

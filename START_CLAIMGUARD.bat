@echo off
cd /d "%~dp0"
echo ClaimGuard AI - Local Research Portal
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto failure
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failure
".venv\Scripts\python.exe" start_claimguard.py --open-browser
if errorlevel 1 goto failure
exit /b 0
:failure
echo Setup failed. Verify that Python 3.12 and internet access are available, and see README.md.
pause
exit /b 1

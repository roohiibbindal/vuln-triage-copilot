@echo off
REM One-time setup from the project root:  scripts\windows\setup.bat
python -m venv .venv || goto :error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu || goto :error
pip install -r requirements.txt || goto :error
pip install -e . || goto :error
if not exist .env copy .env.example .env
echo Setup complete. Next: scripts\windows\run_pipeline.bat
goto :eof
:error
echo Setup failed with error %errorlevel%.
exit /b %errorlevel%

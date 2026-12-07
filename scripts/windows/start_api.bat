@echo off
REM Starts the FastAPI backend on http://127.0.0.1:8000 (docs at /docs).
call .venv\Scripts\activate.bat
uvicorn api.main:app --host 127.0.0.1 --port 8000

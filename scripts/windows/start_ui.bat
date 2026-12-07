@echo off
REM Starts the Streamlit UI on http://localhost:8501 (the API must already be running).
call .venv\Scripts\activate.bat
streamlit run app\streamlit_app.py

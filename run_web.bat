@echo off
rem Web version (Streamlit) without console window; browser opens itself.
rem If nothing opens, run in terminal: python -m streamlit run app.py
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m streamlit run app.py

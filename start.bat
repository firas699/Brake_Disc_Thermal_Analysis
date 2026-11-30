@echo off
REM Startet die Bremsscheiben-Thermoanalyse im Browser (http://localhost:8501)
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 -m streamlit run app.py
) else (
    python -m streamlit run app.py
)
pause

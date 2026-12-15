@echo off
cd /d "%~dp0"
echo Starting CRISPR-Cas9 PINN + WGAN FYP Prototype...
echo Press Ctrl+C in this window to stop the server.
python -m streamlit run app.py
pause


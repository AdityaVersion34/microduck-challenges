@echo off
rem Double-click to compare sprint policies in the browser. Close this window to stop it.
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
%PY% -c "import streamlit" 2>nul || uv pip install --python %PY% streamlit==1.68.0
echo Starting, this takes a few seconds...
%PY% -m streamlit run src\microduck_challenges\evaluation\app.py --server.address localhost --server.showEmailPrompt false --server.fileWatcherType none --browser.gatherUsageStats false --client.toolbarMode minimal --theme.base light
pause

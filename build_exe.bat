@echo off
REM Сборка AI Bass Equalizer в ui_main.exe
cd /d "%~dp0"

echo Installing/updating dependencies...
pip install -r requirements.txt >nul
pip install pyinstaller >nul

echo Building executable...
pyinstaller --onefile --noconsole ui_main.py

echo.
echo Done. Check the dist folder for ui_main.exe
pause


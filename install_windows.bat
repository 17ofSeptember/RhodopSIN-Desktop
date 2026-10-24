@echo off
REM RhodopSIN - Windows installation (creates .venv in the project folder and RhodopSIN shortcuts)
setlocal
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% -c "import sys; assert sys.version_info >= (3, 11), 'Python 3.11+ required'" || goto :err
%PY% -m venv .venv || goto :err
call .venv\Scripts\python -m pip install --upgrade pip
call .venv\Scripts\python -m pip install -r requirements.txt || goto :err
where ffmpeg >nul 2>nul || echo WARNING: ffmpeg was not found on PATH. Install FFmpeg (https://www.gyan.dev/ffmpeg/builds/) or choose it later in Tools ^> Hardware ^& FFmpeg.
where ffprobe >nul 2>nul || echo WARNING: ffprobe was not found on PATH.

REM Desktop and Start Menu shortcuts with the RhodopSIN icon (pythonw: no console window)
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ws = New-Object -ComObject WScript.Shell; $app = (Get-Location).Path;" ^
  "foreach ($dir in @([Environment]::GetFolderPath('Desktop'), (Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'))) {" ^
  "  $s = $ws.CreateShortcut((Join-Path $dir 'RhodopSIN.lnk'));" ^
  "  $s.TargetPath = (Join-Path $app '.venv\Scripts\pythonw.exe'); $s.Arguments = '-m rhodopsin';" ^
  "  $s.WorkingDirectory = $app; $s.IconLocation = (Join-Path $app 'rhodopsin\assets\rhodopsin.ico') + ',0';" ^
  "  $s.Description = 'RhodopSIN - Spectral Video Modulation and Frequency Analysis'; $s.Save() }"
echo.
echo Installation complete. Start RhodopSIN from the Desktop / Start Menu shortcut or with run_rhodopsin.bat
exit /b 0
:err
echo Installation failed.
exit /b 1

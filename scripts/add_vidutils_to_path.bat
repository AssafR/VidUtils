@echo off
if not exist "%~dp0..\.venv\Scripts\trim-padding.exe" (
    echo VidUtils is not installed in its project environment.
    echo Run uv sync from the VidUtils project directory first.
    exit /b 1
)

for %%I in ("%~dp0..\.venv\Scripts") do set "PATH=%%~fI;%PATH%"
echo VidUtils commands are available in this CMD session.

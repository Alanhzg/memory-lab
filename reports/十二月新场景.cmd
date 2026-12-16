@echo off
if exist "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" (
    start "" "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" "%~dp0december\personal.html"
) else (
    start "" "%~dp0december\personal.html"
)

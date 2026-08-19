@echo off
rem ========================================================================
rem Errors.cmd - Windows entry point for the seven-check verification gate.
rem
rem The implementation lives in Errors.py because cmd.exe is unreliable at
rem coordinating several independent subprocesses and collecting their output.
rem Errors.py starts all seven checks concurrently, writes Errors.md, and
rem returns non-zero when any check fails. The gate remains strictly check-only.
rem ========================================================================

setlocal
python "%~dp0Errors.py"
set "GATE_RC=%ERRORLEVEL%"
endlocal & exit /b %GATE_RC%

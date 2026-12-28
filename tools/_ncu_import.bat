@echo off
rem Import a saved Nsight Compute report and dump its details page.
rem Usage: tools\_ncu_import.bat [report path]   (default: build\ncu_wa.ncu-rep)
rem Env overrides: RELAY_NCU = path to ncu.bat / ncu.exe (default: found on PATH)
setlocal EnableExtensions
set "ROOT=%~dp0.."
set "REP=%~1"
if "%REP%"=="" set "REP=%ROOT%\build\ncu_wa.ncu-rep"
if not exist "%REP%" goto :no_rep

set "NCU=%RELAY_NCU%"
if not "%NCU%"=="" goto :have_ncu
for /f "delims=" %%i in ('where ncu.bat 2^>nul') do if not defined NCU set "NCU=%%i"
if not defined NCU for /f "delims=" %%i in ('where ncu.exe 2^>nul') do if not defined NCU set "NCU=%%i"
if not defined NCU goto :no_ncu
:have_ncu

call "%NCU%" --import "%REP%" --page details > "%ROOT%\build\ncu_wa_details.txt" 2>&1
exit /b %errorlevel%

:no_rep
echo [ncu_import] ERROR: report not found: %REP% (run tools\_ncu.bat first, or pass a report path). 1>&2
exit /b 1

:no_ncu
echo [ncu_import] ERROR: ncu not found. Set RELAY_NCU to your ncu.bat or ncu.exe path. 1>&2
exit /b 1

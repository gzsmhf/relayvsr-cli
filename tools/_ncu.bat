@echo off
rem Profile the tiled window-attention kernel with Nsight Compute.
rem Requires: a built build\ops_window_attn_calls_check.exe and tools\dump\window_attn_calls.
rem Env overrides: RELAY_NCU = path to ncu.bat / ncu.exe (default: found on PATH)
setlocal EnableExtensions
set "ROOT=%~dp0.."

set "NCU=%RELAY_NCU%"
if not "%NCU%"=="" goto :have_ncu
for /f "delims=" %%i in ('where ncu.bat 2^>nul') do if not defined NCU set "NCU=%%i"
if not defined NCU for /f "delims=" %%i in ('where ncu.exe 2^>nul') do if not defined NCU set "NCU=%%i"
if not defined NCU goto :no_ncu
:have_ncu

if not exist "%ROOT%\build\ops_window_attn_calls_check.exe" goto :no_exe
if not exist "%ROOT%\tools\dump\window_attn_calls" goto :no_dump

call "%NCU%" --kernel-name regex:window_attn_tiled --launch-count 1 --section SpeedOfLight --section MemoryWorkloadAnalysis --section WarpStateStats -o "%ROOT%\build\ncu_wa" -f "%ROOT%\build\ops_window_attn_calls_check.exe" "%ROOT%\tools\dump\window_attn_calls" > "%ROOT%\build\ncu_wa.log" 2>&1
exit /b %errorlevel%

:no_ncu
echo [ncu] ERROR: ncu not found. Set RELAY_NCU to your ncu.bat or ncu.exe path. 1>&2
exit /b 1

:no_exe
echo [ncu] ERROR: build\ops_window_attn_calls_check.exe not found (build the project first). 1>&2
exit /b 1

:no_dump
echo [ncu] ERROR: tools\dump\window_attn_calls not found (generate parity dumps first). 1>&2
exit /b 1

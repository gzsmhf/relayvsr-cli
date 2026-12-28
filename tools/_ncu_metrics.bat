@echo off
rem Collect selected Nsight Compute metrics for the tiled window-attention kernel.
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

set "MET=l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__issue_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum"
call "%NCU%" --kernel-name regex:window_attn_tiled --launch-count 1 --metrics %MET% "%ROOT%\build\ops_window_attn_calls_check.exe" "%ROOT%\tools\dump\window_attn_calls" > "%ROOT%\build\ncu_wa_metrics.log" 2>&1
exit /b %errorlevel%

:no_ncu
echo [ncu_metrics] ERROR: ncu not found. Set RELAY_NCU to your ncu.bat or ncu.exe path. 1>&2
exit /b 1

:no_exe
echo [ncu_metrics] ERROR: build\ops_window_attn_calls_check.exe not found (build the project first). 1>&2
exit /b 1

:no_dump
echo [ncu_metrics] ERROR: tools\dump\window_attn_calls not found (generate parity dumps first). 1>&2
exit /b 1

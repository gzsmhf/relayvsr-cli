@echo off
rem Compile window_attn.cu with nvcc -Xptxas -v to inspect register usage / spills.
rem Env overrides:
rem   RELAY_VS_VCVARS  path to vcvarsall.bat (auto-detected via vswhere if unset)
rem   RELAY_NVCC       path to nvcc.exe (auto-detected on PATH if unset)
setlocal EnableExtensions
set "ROOT=%~dp0.."

if not "%RELAY_VS_VCVARS%"=="" goto :have_vcvars
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" set "VSWHERE=%ProgramFiles%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :no_vcvars
set "VS_TMP=%TEMP%\relayvsr_vswhere_%RANDOM%.txt"
"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%VS_TMP%" 2>nul
set "VSINSTALL="
set /p VSINSTALL=<"%VS_TMP%"
del "%VS_TMP%" >nul 2>nul
if not defined VSINSTALL goto :no_vcvars
set "RELAY_VS_VCVARS=%VSINSTALL%\VC\Auxiliary\Build\vcvarsall.bat"
if not exist "%RELAY_VS_VCVARS%" goto :no_vcvars
:have_vcvars

call "%RELAY_VS_VCVARS%" x64 >nul || exit /b 1

set "NVCC=%RELAY_NVCC%"
if not "%NVCC%"=="" goto :have_nvcc
for /f "delims=" %%i in ('where nvcc.exe 2^>nul') do if not defined NVCC set "NVCC=%%i"
if not defined NVCC goto :no_nvcc
:have_nvcc

if not exist "%ROOT%\build" mkdir "%ROOT%\build"
"%NVCC%" -DNOMINMAX -DWIN32_LEAN_AND_MEAN -D_CRT_SECURE_NO_WARNINGS -I"%ROOT%\src" -I"%ROOT%\third_party\tela\native\src" -I"%ROOT%\third_party\tela\native\include" -D_WINDOWS -std=c++20 --generate-code=arch=compute_86,code=[compute_86,sm_86] -Xcompiler=-MD,/utf-8,/Zc:preprocessor,/Zc:__cplusplus -Xptxas -v -x cu -c "%ROOT%\src\models\relayvsr\window_attn.cu" -o "%ROOT%\build\wa_ptxas_check.obj"
exit /b %errorlevel%

:no_vcvars
echo [ptxas] ERROR: vcvarsall.bat not found. Set RELAY_VS_VCVARS to your "VC\Auxiliary\Build\vcvarsall.bat" path. 1>&2
exit /b 1

:no_nvcc
echo [ptxas] ERROR: nvcc.exe not found on PATH. Set RELAY_NVCC to your nvcc.exe path. 1>&2
exit /b 1

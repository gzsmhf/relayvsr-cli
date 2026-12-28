@echo off
rem RelayVSR Windows build script
rem
rem Why not the Visual Studio generator:
rem   Some VS Build Tools installs have no "CUDA *.props" under
rem   MSBuild\Microsoft\VC\v170\BuildCustomizations (the CUDA VS integration
rem   component is not installed), so CMakeDetermineCUDACompiler fails with
rem   the VS generator. The Ninja generator plus vcvarsall works: CMake drives
rem   nvcc/cl directly and needs no VS CUDA integration.
rem
rem Keep every line ASCII. cmd.exe parses this file with the active code page
rem   (GBK here); non-ASCII comment text gets mangled into bogus commands.
rem
rem Usage:
rem   tools\win_build.bat              configure + build
rem   tools\win_build.bat configure    configure only
rem   tools\win_build.bat build        build only (needs a configured tree)
rem
rem Environment overrides:
rem   RELAY_VS_VCVARS   path to vcvarsall.bat (auto-detected via vswhere if unset)
rem   RELAY_NINJA       path to ninja.exe (auto-detected on PATH if unset)
rem   RELAY_JOBS        parallel jobs (default 10; lower if RAM is tight)

setlocal EnableExtensions
set "ROOT=%~dp0.."
set "STAGE=%~1"
if "%STAGE%"=="" set "STAGE=all"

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

if not "%RELAY_NINJA%"=="" goto :have_ninja
for /f "delims=" %%i in ('where ninja 2^>nul') do if not defined RELAY_NINJA set "RELAY_NINJA=%%i"
if not defined RELAY_NINJA goto :no_ninja
:have_ninja

if "%RELAY_JOBS%"=="" set "RELAY_JOBS=10"

call "%RELAY_VS_VCVARS%" x64 || exit /b 1

if "%STAGE%"=="build" goto :build

:configure
cmake -S "%ROOT%" -B "%ROOT%\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_MAKE_PROGRAM="%RELAY_NINJA%" || exit /b 1
if "%STAGE%"=="configure" goto :eof

:build
cmake --build "%ROOT%\build" --parallel %RELAY_JOBS% || exit /b 1
goto :eof

:no_vcvars
echo [win_build] ERROR: vcvarsall.bat not found. Set RELAY_VS_VCVARS to your "VC\Auxiliary\Build\vcvarsall.bat" path. 1>&2
exit /b 1

:no_ninja
echo [win_build] ERROR: ninja.exe not found on PATH. Set RELAY_NINJA to your ninja.exe path. 1>&2
exit /b 1

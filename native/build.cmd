@echo off
setlocal
rem Run from an x64 Native Tools Command Prompt for Visual Studio 2022.
set "out=%~f1"
if not defined out set "out=%~dp0..\build\native"
set "baseline=%~dp0native_parallel_reference.cpp"
if not exist "%out%\" mkdir "%out%" || exit /b 1
pushd "%out%" || exit /b 1
cl /nologo /O2 /std:c++20 /EHsc /LD "%~dp0native_ticks.cpp" /Fo:native_ticks.obj /Fe:native_ticks.dll
if errorlevel 1 goto failed
cl /nologo /O2 /arch:AVX2 /openmp /std:c++20 /EHsc /LD "%~dp0native_parallel.cpp" /Fo:native_parallel_opt.obj /Fe:native_parallel_opt.dll
if errorlevel 1 goto failed
cl /nologo /O2 /openmp /std:c++20 /EHsc /LD "%baseline%" /Fo:native_parallel.obj /Fe:native_parallel.dll
if errorlevel 1 goto failed
:done
popd
exit /b 0
:failed
popd
exit /b 1

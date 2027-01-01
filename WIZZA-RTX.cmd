@echo off
setlocal
if not defined WIZZA_RTX_PROFILE set "WIZZA_RTX_PROFILE=micro"
call "%~dp0WIZZA.cmd" %*
exit /b %errorlevel%

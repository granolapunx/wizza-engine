@echo off
setlocal
if not defined WIZZA_RTX_PROFILE set "WIZZA_RTX_PROFILE=micro"
if not defined WIZZA_MICRO_Q4_PLE_IO set "WIZZA_MICRO_Q4_PLE_IO=ram"
if not defined WIZZA_MICRO_Q4_RESERVE_MIB set "WIZZA_MICRO_Q4_RESERVE_MIB=512"
if not defined WIZZA_DRAFT_CONF set "WIZZA_DRAFT_CONF=0.30"
call "%~dp0WIZZA.cmd" %*
exit /b %errorlevel%

@echo off
rem Removes the mod again (deletes only the SousChefDump folder inside PlateUp's Mods folder).
setlocal
set "GAME=%~1"
if "%GAME%"=="" set "GAME=C:\Program Files (x86)\Steam\steamapps\common\PlateUp\PlateUp"
if exist "%GAME%\Mods\SousChefDump" (rmdir /S /Q "%GAME%\Mods\SousChefDump" && echo Removed "%GAME%\Mods\SousChefDump") else echo Nothing to remove

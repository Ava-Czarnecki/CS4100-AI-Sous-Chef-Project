@echo off
rem Copies the built mod into PlateUp's Mods folder (the folder the game's own log says it searches).
rem Usage: install_mod.bat ["C:\path\to\steamapps\common\PlateUp\PlateUp"]
setlocal
set "GAME=%~1"
if "%GAME%"=="" set "GAME=C:\Program Files (x86)\Steam\steamapps\common\PlateUp\PlateUp"
if not exist "%~dp0build\SousChefDump.dll" (echo Run build.bat first & exit /b 1)
if not exist "%GAME%\PlateUp.exe" (echo PlateUp.exe not found in "%GAME%" & exit /b 1)
mkdir "%GAME%\Mods\SousChefDump" 2>nul
copy /Y "%~dp0build\SousChefDump.dll" "%GAME%\Mods\SousChefDump\" >nul && echo Installed to "%GAME%\Mods\SousChefDump"
echo Start PlateUp, begin a day, then look for:  %USERPROFILE%\AppData\LocalLow\It's Happening\PlateUp\sous_chef_state.json
echo Log: %USERPROFILE%\AppData\LocalLow\It's Happening\PlateUp\Player.log  (search for SousChefDump)

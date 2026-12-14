@echo off
rem Builds SousChefDump.dll with the .NET Framework compiler that ships with Windows (no SDK needed).
rem Usage: build.bat ["C:\path\to\PlateUp\PlateUp\PlateUp_Data\Managed"]
setlocal
set "MANAGED=%~1"
if "%MANAGED%"=="" set "MANAGED=C:\Program Files (x86)\Steam\steamapps\common\PlateUp\PlateUp\PlateUp_Data\Managed"
set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist build mkdir build
"%CSC%" /nologo /target:library /out:build\SousChefDump.dll /noconfig /nostdlib+ ^
  /r:"%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\mscorlib.dll" ^
  /r:"%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\System.dll" ^
  /r:"%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\System.Core.dll" ^
  /r:"%MANAGED%\netstandard.dll" ^
  /r:"%MANAGED%\KitchenMods.dll" /r:"%MANAGED%\Kitchen.Common.dll" /r:"%MANAGED%\KitchenMode.dll" ^
  /r:"%MANAGED%\Kitchen.Persistence.dll" /r:"%MANAGED%\Kitchen.Layouts.dll" /r:"%MANAGED%\Kitchen.Networking.dll" ^
  /r:"%MANAGED%\Kitchen.GameData.dll" /r:"%MANAGED%\Kitchen.RestaurantMode.dll" ^
  /r:"%MANAGED%\Unity.Entities.dll" /r:"%MANAGED%\Unity.Collections.dll" ^
  /r:"%MANAGED%\UnityEngine.CoreModule.dll" /r:"%MANAGED%\UnityEngine.dll" ^
  StateDump.cs
if errorlevel 1 (echo BUILD FAILED & exit /b 1)
echo Built build\SousChefDump.dll

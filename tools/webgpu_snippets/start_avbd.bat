@echo off
set "DIR=%~dp0"
set "DIR=%DIR:\=/%"
start "" "file:///%DIR%index.html?snippet=deformable_surface&solver=avbd"

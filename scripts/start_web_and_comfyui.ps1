# Launch PyActionSprite Web Studio and ComfyUI backend together
$VenvPython = "E:/Project/PyReBack_venv/Scripts/python.exe"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location -Path $RepoRoot

Write-Host "=======================================================================" -ForegroundColor Cyan
Write-Host "Starting PyActionSprite Web Studio + ComfyUI Backend..." -ForegroundColor Cyan
Write-Host "=======================================================================" -ForegroundColor Cyan

& $VenvPython -m py_action_sprite.web.app --with-comfyui --port 7860 --inbrowser

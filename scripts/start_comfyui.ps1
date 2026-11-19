# Launch ComfyUI with lowvram optimization for PyActionSprite
$VenvPython = "E:\Project\PyReBack_venv\Scripts\python.exe"
Set-Location -Path (Join-Path $PSScriptRoot "..\comfyui")
& $VenvPython main.py --lowvram --port 8188 --listen 127.0.0.1

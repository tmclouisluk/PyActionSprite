@echo off
echo Starting ComfyUI for PyActionSprite (GTX 1050 Ti low-vram mode)...
call "E:\Project\PyReBack_venv\Scripts\activate.bat"
cd /d "%~dp0\..\comfyui"
python main.py --lowvram --port 8188 --listen 127.0.0.1
pause

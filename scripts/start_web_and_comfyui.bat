@echo off
echo =======================================================================
echo Starting PyActionSprite Studio + ComfyUI Backend
echo =======================================================================
call "E:\Project\PyReBack_venv\Scripts\activate.bat"
cd /d "%~dp0\.."

echo [*] Launching PyActionSprite Web Studio with ComfyUI auto-backend...
python -m py_action_sprite.web.app --with-comfyui --port 7860 --inbrowser

pause

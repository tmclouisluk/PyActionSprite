"""Automated setup script for ComfyUI with SD 1.5 + ControlNet OpenPose + IP-Adapter.

All dependencies, models, and custom nodes are self-contained strictly within
this repository (under ./comfyui).

This script performs:
1. Verifies PyTorch with CUDA in the active virtual environment.
2. Clones and sets up ComfyUI in ./comfyui.
3. Installs ComfyUI dependencies (requirements.txt, torchsde, aiohttp, kornia).
4. Clones ComfyUI_IPAdapter_plus into ./comfyui/custom_nodes.
5. Downloads all required model weights directly into ./comfyui/models/:
   - SD 1.5 Base Checkpoint (v1-5-pruned-emaonly.safetensors)
   - ControlNet OpenPose SD 1.5 (control_v11p_sd15_openpose.safetensors)
   - IP-Adapter SD 1.5 (ip-adapter_sd15.safetensors)
   - CLIP-Vision ViT-H Image Encoder (model.safetensors)
6. Generates one-click Windows launcher scripts (start_comfyui.bat & start_comfyui.ps1)
   with --lowvram enabled for the GTX 1050 Ti.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COMFY_DIR = PROJECT_ROOT / "comfyui"
PYTHON_EXE = sys.executable


def run_cmd(args, desc=""):
    """Execute a shell command with output streaming."""
    print(f"\n[+] {desc}...")
    result = subprocess.run(args, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print(f"[-] Command failed with return code {result.returncode}: {' '.join(str(a) for a in args)}")
        return False
    return True


def verify_torch_cuda():
    """Verify PyTorch with CUDA is available in the environment."""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            print(f"[✓] PyTorch {torch.__version__} with CUDA is active. GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
            return True
        else:
            print("[!] PyTorch is installed without CUDA support.")
    except ImportError:
        print("[*] PyTorch not detected.")

    cmd = [
        PYTHON_EXE, "-m", "pip", "install",
        "torch", "torchvision", "torchaudio",
        "--index-url", "https://download.pytorch.org/whl/cu126",
    ]
    return run_cmd(cmd, "Installing PyTorch with CUDA 12.6")


def setup_comfyui_repo():
    """Clone ComfyUI into ./comfyui if not present and install dependencies."""
    if not COMFY_DIR.exists():
        print("[*] Cloning ComfyUI repository...")
        cmd = ["git", "clone", "https://github.com/comfyanonymous/ComfyUI.git", str(COMFY_DIR)]
        if not run_cmd(cmd, "Cloning ComfyUI"):
            return False
    else:
        print("[✓] ComfyUI repository already exists.")

    # Remove any extra_model_paths.yaml to ensure everything is strictly self-contained
    extra_yaml = COMFY_DIR / "extra_model_paths.yaml"
    if extra_yaml.exists():
        try:
            extra_yaml.unlink()
            print("[*] Removed external extra_model_paths.yaml to keep setup strictly inside repo.")
        except Exception:
            pass

    # Install ComfyUI requirements
    req_file = COMFY_DIR / "requirements.txt"
    if req_file.exists():
        cmd = [PYTHON_EXE, "-m", "pip", "install", "-r", str(req_file)]
        run_cmd(cmd, "Installing ComfyUI requirements")

    # Install extra packages for IP-Adapter, ControlNet, and HuggingFace Hub
    extra_pkgs = ["torchsde", "aiohttp", "kornia", "huggingface_hub"]
    cmd = [PYTHON_EXE, "-m", "pip", "install"] + extra_pkgs
    run_cmd(cmd, "Installing extra dependencies (torchsde, aiohttp, kornia, huggingface_hub)")

    return True


def setup_custom_nodes():
    """Clone ComfyUI_IPAdapter_plus custom node."""
    custom_nodes_dir = COMFY_DIR / "custom_nodes"
    custom_nodes_dir.mkdir(parents=True, exist_ok=True)

    ipadapter_plus_dir = custom_nodes_dir / "ComfyUI_IPAdapter_plus"
    if not ipadapter_plus_dir.exists():
        cmd = ["git", "clone", "https://github.com/cubiq/ComfyUI_IPAdapter_plus.git", str(ipadapter_plus_dir)]
        run_cmd(cmd, "Cloning ComfyUI_IPAdapter_plus custom node")
    else:
        print("[✓] ComfyUI_IPAdapter_plus already installed.")


def download_models():
    """Download SD 1.5, ControlNet OpenPose, IP-Adapter, and CLIP-Vision weights."""
    from huggingface_hub import hf_hub_download

    models_dir = COMFY_DIR / "models"

    # 1. SD 1.5 Base Checkpoint (into models/checkpoints)
    ckpt_dir = models_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = ckpt_dir / "v1-5-pruned-emaonly.safetensors"
    if not ckpt_file.exists():
        print("\n[*] Downloading SD 1.5 Base Checkpoint (~3.97 GB)...")
        try:
            dl_path = hf_hub_download(
                repo_id="runwayml/stable-diffusion-v1-5",
                filename="v1-5-pruned-emaonly.safetensors",
                local_dir=str(ckpt_dir),
            )
            print(f"[✓] SD 1.5 Checkpoint downloaded: {dl_path}")
        except Exception as e:
            print(f"[-] Error downloading SD 1.5 checkpoint: {e}")
    else:
        print(f"[✓] SD 1.5 Checkpoint already exists: {ckpt_file.name}")

    # 2. ControlNet OpenPose SD 1.5 (into models/controlnet)
    cnet_dir = models_dir / "controlnet"
    cnet_dir.mkdir(parents=True, exist_ok=True)
    cnet_file = cnet_dir / "control_v11p_sd15_openpose.safetensors"
    if not cnet_file.exists():
        print("\n[*] Downloading ControlNet OpenPose SD 1.5 fp16 (~689 MB)...")
        try:
            dl_path = hf_hub_download(
                repo_id="comfyanonymous/ControlNet-v1-1_fp16_safetensors",
                filename="control_v11p_sd15_openpose_fp16.safetensors",
                local_dir=str(cnet_dir),
            )
            fp16_file = Path(dl_path)
            # Copy/rename to standard filename expected by ComfyUIConfig
            if fp16_file.exists() and not cnet_file.exists():
                shutil.copy2(fp16_file, cnet_file)
            print("[✓] ControlNet OpenPose downloaded and configured.")
        except Exception as e:
            print(f"[-] Error downloading ControlNet weights: {e}")
    else:
        print(f"[✓] ControlNet OpenPose already exists: {cnet_file.name}")

    # 3. IP-Adapter SD 1.5 (into models/ipadapter)
    ipadapter_dir = models_dir / "ipadapter"
    ipadapter_dir.mkdir(parents=True, exist_ok=True)
    ipadapter_file = ipadapter_dir / "ip-adapter_sd15.safetensors"
    if not ipadapter_file.exists():
        print("\n[*] Downloading IP-Adapter SD 1.5 (~44 MB)...")
        try:
            dl_path = hf_hub_download(
                repo_id="h94/IP-Adapter",
                filename="models/ip-adapter_sd15.safetensors",
                local_dir=str(ipadapter_dir),
            )
            nested = ipadapter_dir / "models" / "ip-adapter_sd15.safetensors"
            if nested.exists() and not ipadapter_file.exists():
                shutil.move(str(nested), str(ipadapter_file))
                # Clean up empty models folder if created
                try:
                    (ipadapter_dir / "models").rmdir()
                except Exception:
                    pass
            print(f"[✓] IP-Adapter SD 1.5 downloaded: {ipadapter_file.name}")
        except Exception as e:
            print(f"[-] Error downloading IP-Adapter weights: {e}")
    else:
        print(f"[✓] IP-Adapter SD 1.5 already exists: {ipadapter_file.name}")

    # 4. CLIP-Vision ViT-H-14 (into models/clip_vision)
    clip_vision_dir = models_dir / "clip_vision"
    clip_vision_dir.mkdir(parents=True, exist_ok=True)
    clip_vision_file = clip_vision_dir / "model.safetensors"
    if not clip_vision_file.exists():
        print("\n[*] Downloading CLIP-Vision ViT-H image encoder (~2.4 GB)...")
        try:
            dl_path = hf_hub_download(
                repo_id="h94/IP-Adapter",
                filename="models/image_encoder/model.safetensors",
                local_dir=str(clip_vision_dir),
            )
            nested_clip = clip_vision_dir / "models" / "image_encoder" / "model.safetensors"
            if nested_clip.exists() and not clip_vision_file.exists():
                shutil.move(str(nested_clip), str(clip_vision_file))
                try:
                    shutil.rmtree(str(clip_vision_dir / "models"))
                except Exception:
                    pass
            print(f"[✓] CLIP-Vision image encoder downloaded: {clip_vision_file.name}")
        except Exception as e:
            print(f"[-] Error downloading CLIP-Vision weights: {e}")
    else:
        print(f"[✓] CLIP-Vision image encoder already exists: {clip_vision_file.name}")

    # Ensure standard alias for ComfyUI_IPAdapter_plus regex matching exists
    vit_h_alias = clip_vision_dir / "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"
    if clip_vision_file.exists() and not vit_h_alias.exists():
        try:
            os.link(str(clip_vision_file), str(vit_h_alias))
        except Exception:
            shutil.copy2(clip_vision_file, vit_h_alias)
        print(f"[✓] Linked CLIP-Vision alias: {vit_h_alias.name}")


def create_launchers():
    """Create one-click Windows launcher scripts."""
    scripts_dir = PROJECT_ROOT / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    # 1. ComfyUI standalone launcher
    bat_path = scripts_dir / "start_comfyui.bat"
    bat_content = f"""@echo off
echo Starting ComfyUI for PyActionSprite (GTX 1050 Ti low-vram mode)...
call "{PROJECT_ROOT.parent / 'PyReBack_venv' / 'Scripts' / 'activate.bat'}"
cd /d "%~dp0\\..\\comfyui"
python main.py --lowvram --port 8188 --listen 127.0.0.1
pause
"""
    bat_path.write_text(bat_content, encoding="utf-8")

    ps1_path = scripts_dir / "start_comfyui.ps1"
    ps1_content = f"""# Launch ComfyUI with lowvram optimization for PyActionSprite
$VenvPython = "{PYTHON_EXE}"
Set-Location -Path (Join-Path $PSScriptRoot "..\\comfyui")
& $VenvPython main.py --lowvram --port 8188 --listen 127.0.0.1
"""
    ps1_path.write_text(ps1_content, encoding="utf-8")

    # 2. Combined Studio + ComfyUI launcher
    combo_bat = scripts_dir / "start_web_and_comfyui.bat"
    combo_bat_content = f"""@echo off
echo =======================================================================
echo Starting PyActionSprite Studio + ComfyUI Backend
echo =======================================================================
call "{PROJECT_ROOT.parent / 'PyReBack_venv' / 'Scripts' / 'activate.bat'}"
cd /d "%~dp0\\.."
echo [*] Launching PyActionSprite Web Studio with ComfyUI auto-backend...
python -m py_action_sprite.web.app --with-comfyui --port 7860 --inbrowser
pause
"""
    combo_bat.write_text(combo_bat_content, encoding="utf-8")

    combo_ps1 = scripts_dir / "start_web_and_comfyui.ps1"
    combo_ps1_content = f"""# Launch PyActionSprite Web Studio and ComfyUI backend together
$VenvPython = "{PYTHON_EXE}"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location -Path $RepoRoot
Write-Host "Starting PyActionSprite Web Studio + ComfyUI Backend..." -ForegroundColor Cyan
& $VenvPython -m py_action_sprite.web.app --with-comfyui --port 7860 --inbrowser
"""
    combo_ps1.write_text(combo_ps1_content, encoding="utf-8")

    # 3. Root launchers
    root_bat = PROJECT_ROOT / "start_studio.bat"
    root_bat.write_text('@echo off\ncall "%~dp0scripts\\start_web_and_comfyui.bat"\n', encoding="utf-8")

    root_ps1 = PROJECT_ROOT / "start_studio.ps1"
    root_ps1.write_text('& (Join-Path $PSScriptRoot "scripts\\start_web_and_comfyui.ps1")\n', encoding="utf-8")

    print(f"[✓] Created launcher scripts in scripts/ and project root.")


def main():
    print("=" * 70)
    print("PyActionSprite: Self-Contained ComfyUI + SD 1.5 + ControlNet + IP-Adapter Setup")
    print("=" * 70)

    # 1. PyTorch CUDA
    if not verify_torch_cuda():
        print("[-] PyTorch CUDA check failed.")
        sys.exit(1)

    # 2. ComfyUI Core
    if not setup_comfyui_repo():
        print("[-] Failed to setup ComfyUI.")
        sys.exit(1)

    # 3. Custom Nodes
    setup_custom_nodes()

    # 4. Model Downloads (strictly within repo under ./comfyui/models)
    download_models()

    # 5. Launchers
    create_launchers()

    print("\n" + "=" * 70)
    print("🎉 ComfyUI setup complete! All components are self-contained in ./comfyui")
    print(f"To start ComfyUI, run: powershell scripts/start_comfyui.ps1")
    print(f"Or run: scripts\\start_comfyui.bat")
    print("=" * 70)


if __name__ == "__main__":
    main()

# PyActionSprite 🎮

> **Local AI-Powered 2D Character Action Sprite Generation Pipeline**  
> Transform a single static 2D character PNG into an engine-ready animated sprite sequence, packed sprite sheet, and metadata manifest in milliseconds.

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-457%20passed%20(100%25)-brightgreen.svg)](tests/)
[![Architecture](https://img.shields.io/badge/Architecture-Feature--First%20Clean-orange.svg)](docs/architecture.md)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🌟 Key Highlights

* **100% Identity Preservation:** Procedural skeletal rigging and 2D mesh deformation preserve every pixel, line, and shading nuance of your original artwork with zero temporal hallucination or identity drift.
* **Instant Local Execution:** Generates 8 to 16 full-resolution frames in under **200 milliseconds** on CPU or entry-level GPU (< 500 MB VRAM).
* **Game Engine Ready:** Direct export adapters for **Godot 4**, **Unity**, and **Phaser 3 / PixiJS** Texture Atlas JSON.
* **Ground Baseline Anchoring (Feature 6.1):** Dynamic foot contact stabilization eliminates vertical foot flutter in game platformers.
* **Squash & Stretch Dynamics (Feature 6.2):** Volume-preserving secondary animation physics give characters lifelike weight, anticipation, and impact.
* **Multi-Layout Atlas Packing (Feature 6.3):** Single-click packing into **Horizontal Strip**, **Grid Matrix**, **Vertical Strip**, or **Individual PNGs**.
* **Interactive Onion-Skinning (Feature 6.5):** 3-tier visual registration preview (Red = Prev, Cyan = Next) in the Web Studio.
* **PyReBack Matting Integration:** Automated background removal, guided filter alpha smoothing, and Euclidean color despill.

---

## 📐 System Architecture

PyActionSprite is engineered according to **Feature-First Clean Architecture** principles across four concentric layers:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        4. Presentation Layer                           │
│      [CLI: pyactionsprite]          [Web Studio: pyactionsprite-web]   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼────────────────────────────────────┐
│                        3. Application Services                         │
│                    [ActionSpritePipeline Service]                      │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼────────────────────────────────────┐
│                         2. Core Domain Engines                         │
│  ┌─────────────────────────┐  ┌─────────────────────────────────────┐  │
│  │ Rigging & Skinning      │  │ Kinematic Actions & Physics         │  │
│  │ • Silhouette Extractor  │  │ • RunCycleAction   • JumpAction     │  │
│  │ • 10-Joint Estimator    │  │ • WalkCycleAction  • IdleAction     │  │
│  │ • Delaunay Mesh / LBS   │  │ • AttackAction     • Squash/Stretch │  │
│  └─────────────────────────┘  └─────────────────────────────────────┘  │
│  ┌─────────────────────────┐  ┌─────────────────────────────────────┐  │
│  │ PyReBack Postprocess    │  │ Sprite Atlas Packer & Manifests     │  │
│  │ • Ground Baseline Anchor│  │ • Horizontal Strip & Grid Matrix    │  │
│  │ • 3-Tier Edge Matting   │  │ • Godot, Unity, Phaser Exporters    │  │
│  └─────────────────────────┘  └─────────────────────────────────────┘  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼────────────────────────────────────┐
│                        1. Domain Model Layer                           │
│  • Enums: ActionType, AtlasLayout, AnchorMode, ManifestFormat          │
│  • Entities: Keypoint, Bone, Frame, SpriteAtlas, RigModel, Config     │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Installation

Clone the repository and install with GUI and developer dependencies:

```powershell
# Activate your virtual environment
& "E:/Project/PyReBack_venv/Scripts/Activate.ps1"

# Install in editable mode
pip install -e ".[gui,dev]"
```

### 2. Command-Line Interface (CLI)

Generate an 8-frame **Run** cycle packed as a horizontal sprite sheet:

```powershell
pyactionsprite -i examples/fox_after.png -a run -n 8 -o output/fox_run.png
```

Generate using **ComfyUI Generative Diffusion** (SD 1.5 + ControlNet OpenPose + IP-Adapter):

```powershell
pyactionsprite -i examples/fox_after.png -a run -n 8 --engine comfyui --comfyui-server 127.0.0.1:8188 -o output/fox_run_diffusion.png
```

Generate a 6-frame **Jump** animation packed in a **Grid layout** with **Unity metadata**:

```powershell
pyactionsprite -i examples/fox_after.png -a jump -n 6 -l grid -m unity -o output/fox_jump.png
```

Batch process an entire directory of characters:

```powershell
pyactionsprite -i "assets/characters/*.png" -a run -n 8 -o "output/sprites/"
```

### 3. Interactive Web Studio

Launch the local Gradio playground in your browser with ComfyUI backend automatically managed:

```powershell
# One-click start (launches both Web Studio and ComfyUI backend)
.\start_studio.ps1
# or double-click start_studio.bat
```

Alternatively, launch via the CLI:
```powershell
pyactionsprite-web --with-comfyui --port 7860
```

* **Drag-and-Drop:** Upload any PNG or JPG character.
* **ComfyUI Integration:** In *Advanced Pipeline Settings*, select `comfyui` engine, check server health, or click **🚀 Start ComfyUI** on demand.
* **Interactive Player:** Live frame-by-frame scrubbing.
* **Onion Skinning:** Toggle 3-tier motion registration (Red = Previous frame, Cyan = Next frame).
* **Instant Export:** Download packed Atlas PNG, ZIP of individual frames, engine manifest JSON, or preview GIF.

### 4. Python API

```python
from py_action_sprite import (
    ActionSpritePipeline,
    ActionType,
    AtlasLayout,
    ManifestFormat,
    PipelineConfig,
)

# Initialize pipeline
pipeline = ActionSpritePipeline()

# Configure and generate
result = pipeline.generate(
    input_image="examples/fox_after.png",
    action=ActionType.RUN,
    number_of_frames=8,
    config=PipelineConfig(
        fps=12,
        layout=AtlasLayout.HORIZONTAL_STRIP,
        manifest_format=ManifestFormat.GODOT_4,
        ground_alignment=True,
        squash_stretch=True,
        export_gif=True,
    ),
    output_path="output/fox_run_atlas.png",
)

print(f"Atlas PNG:     {result.atlas_path}")
print(f"Manifest JSON: {result.manifest_path}")
print(f"Preview GIF:   {result.gif_path}")
```

---

## 🏃 Supported Actions Catalog

All motions are mathematically parameterized by phase $t \in [0, 1]$:

| Action | ActionType | Frame Counts | Looping | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Run** | `run` | 6, 8, 12 | **Yes** | Dynamic leg antiphase swing ($\pm 45^\circ$), dual-bump vertical bounce, torso tilt. |
| **Jump** | `jump` | 6, 8, 10 | **No** | 4-stage trajectory: anticipation crouch $\rightarrow$ takeoff thrust $\rightarrow$ apex float $\rightarrow$ landing cushion. |
| **Walk** | `walk` | 6, 8, 12 | **Yes** | Smooth strolling cadence, heel-to-toe roll, gentle vertical oscillation. |
| **Idle** | `idle` | 4, 6, 8 | **Yes** | Torso breathing expansion (2–4 px) and limb micro-sway. |
| **Attack**| `attack` | 6, 8 | **No** | Explosive forward strike with anticipation windup and follow-through recovery. |
| **Dash** | `dash` | 4, 6, 8 | **No** | High-velocity sprint burst with steep forward lean ($25^\circ$). |
| **Hurt** | `hurt` | 4, 6 | **No** | Recoil impact flinch with backward torso compression and recovery. |

---

## 🎮 Game Engine Support

PyActionSprite exports production manifests for all major engines:

| Engine | Manifest Format Flag | Output Description |
| :--- | :--- | :--- |
| **Godot 4** | `-m godot` | Native `SpriteFrames` resource JSON with per-frame bounds and FPS. |
| **Unity** | `-m unity` | Sprite Atlas JSON with normalized pivots, bounding rects, and border padding. |
| **Phaser 3 / PixiJS** | `-m phaser` | Texture Atlas Array format with `frame`, `spriteSourceSize`, and `sourceSize`. |
| **Generic** | `-m generic` | Human-readable JSON containing full frame bounding boxes and timing. |

---

## 📚 Project Documentation

The repository maintains an authoritative documentation suite under [`docs/`](docs/):

* **[User Manual](USER_MANUAL.md) ([docs/user_manual.md](docs/user_manual.md)):** Comprehensive operational guide, CLI flag reference, Web Studio walkthrough, and recipes.
* **[System Architecture](docs/architecture.md):** Concentric layer design, component boundaries, and pipeline sequence diagrams.
* **[Functional Specifications](docs/specifications.md):** Parameter contracts, data schemas, and mathematical formulations for Features 6.1–6.5.
* **[Development Roadmap & Phases](docs/phases.md):** Granular 10-phase roadmap and TDD specifications.
* **[Deep Research](docs/research.md):** Computer vision paradigms benchmark (Procedural vs TPSMM vs Diffusion).

---

## 🧪 Testing & Quality Assurance

PyActionSprite follows strict **Test-Driven Development (TDD)** (Red $\rightarrow$ Green $\rightarrow$ Refactor). No production code exists without an accompanying test.

Execute the full test suite:

```powershell
pytest
```

```
============================ 382 passed in 18.70s =============================
```

Coverage spans:
* Unit tests for domain models, rigging, Delaunay triangulation, and skinning weights.
* Kinematics equations and volume-preserving squash & stretch mathematics.
* Ground baseline anchoring foot detection and compensation.
* Multi-layout atlas packing (Strip, Grid, Vertical) and power-of-two alignment.
* Formal JSON schema validation for Godot, Unity, and Phaser manifests.
* 3-tier onion skin compositing and Gradio Web Studio integration.
* End-to-end integration benchmark with `examples/fox_after.png`.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

# PyActionSprite User Manual

Welcome to the **PyActionSprite** User Manual. This guide provides comprehensive, step-by-step instructions for using PyActionSprite via the **Interactive Web Studio**, the **Command-Line Interface (CLI)**, and the **Python API**.

---

## Table of Contents

1. [Introduction & Overview](#1-introduction--overview)
2. [System Requirements & Installation](#2-system-requirements--installation)
3. [Quick Start Guide](#3-quick-start-guide)
4. [Action Catalog & Motion Kinematics](#4-action-catalog--motion-kinematics)
5. [Interactive Web Studio (Gradio)](#5-interactive-web-studio-gradio)
6. [Command-Line Interface (CLI) Reference](#6-command-line-interface-cli-reference)
7. [Python API Reference](#7-python-api-reference)
8. [Advanced Engine Features](#8-advanced-engine-features)
   - [8.1 Ground-Contact Baseline Anchoring (Feature 6.1)](#81-ground-contact-baseline-anchoring-feature-61)
   - [8.2 Squash & Stretch Secondary Physics (Feature 6.2)](#82-squash--stretch-secondary-physics-feature-62)
   - [8.3 Multi-Layout Sprite Sheet Packing (Feature 6.3)](#83-multi-layout-sprite-sheet-packing-feature-63)
   - [8.4 Game Engine Manifest Exporters (Feature 6.4)](#84-game-engine-manifest-exporters-feature-64)
   - [8.5 Interactive 3-Tier Onion-Skinning (Feature 6.5)](#85-interactive-3-tier-onion-skinning-feature-65)
9. [Input Art Best Practices & PyReBack Integration](#9-input-art-best-practices--pyreback-integration)
10. [Troubleshooting & FAQ](#10-troubleshooting--faq)

---

## 1. Introduction & Overview

**PyActionSprite** is a local AI and procedural animation pipeline that transforms a single static 2D character image (PNG/JPG) into an engine-ready animated sprite sequence, packed sprite sheet atlas, and metadata manifest.

```
┌─────────────────┐       ┌───────────────────────┐       ┌────────────────────────┐
│  Single Static  │  ==>  │    PyActionSprite     │  ==>  │  • Packed Atlas PNG    │
│  Character PNG  │       │  Rig + Kinematics +   │       │  • Engine JSON (Godot, │
│ (e.g. Fox 400x) │       │ PyReBack Postprocess  │       │    Unity, Phaser)      │
└─────────────────┘       └───────────────────────┘       │  • Animated Preview    │
                                                          │  • Individual Frames   │
                                                          └────────────────────────┘
```

### Why PyActionSprite?

* **100% Identity Preservation:** Unlike video diffusion models that hallucinate or drift details between frames, PyActionSprite uses procedural skeletal rigging and mesh deformation to preserve every pixel, texture gradient, and accessory of your original artwork.
* **Instant Local Execution:** Renders 8 to 16 animation frames in under **200 milliseconds** on CPU or low-end GPU (< 500 MB VRAM).
* **Game Engine Ready:** Exports optimized sprite sheets with native metadata manifests for **Godot 4**, **Unity**, and **Phaser 3 / PixiJS**.
* **Zero Foot Flutter:** Built-in **Ground-Contact Baseline Anchoring** pins running and walking characters to a rock-solid floor line.
* **Organic Disney Dynamics:** Built-in volume-preserving **Squash & Stretch** secondary physics give characters lifelike weight and impact.

---

## 2. System Requirements & Installation

### Requirements
* **Operating System:** Windows, macOS, or Linux.
* **Python:** Python 3.10, 3.11, 3.12, or 3.13.
* **Memory / VRAM:** Requires less than 500 MB RAM/VRAM. Fully compatible with entry-level GPUs (e.g., NVIDIA GTX 1050 Ti) or pure CPU execution.

### Installation

From the project root directory, install PyActionSprite in editable development mode:

```powershell
# Activate your virtual environment (e.g., PyReBack_venv)
& "E:/Project/PyReBack_venv/Scripts/Activate.ps1"

# Install with core dependencies and Web UI support
pip install -e ".[gui,dev]"
```

Verify your installation:

```powershell
pyactionsprite --version
pyactionsprite --help
```

---

## 3. Quick Start Guide

Generate your first animation in seconds using the sample asset `examples/fox_after.png`:

### Option A: Run via CLI (Fastest)

```powershell
# Generate an 8-frame Run cycle as a horizontal strip with engine manifest and preview GIF
pyactionsprite -i examples/fox_after.png -a run -n 8 -o output/fox_run.png
```

This generates:
* `output/fox_run.png` (Packed horizontal sprite sheet)
* `output/fox_run.json` (Generic engine metadata manifest)
* `output/fox_run.gif` (Looping animated transparent preview)

### Option B: Launch the Interactive Web Studio

```powershell
pyactionsprite-web
```

Open your browser at `http://127.0.0.1:7860` to upload characters, adjust animation curves, preview live loops, and scrub frame-by-frame with onion-skinning overlays.

### Option C: Python Script

```python
from py_action_sprite import ActionSpritePipeline, ActionType, PipelineConfig

pipeline = ActionSpritePipeline()
result = pipeline.generate(
    input_image="examples/fox_after.png",
    action=ActionType.RUN,
    number_of_frames=8,
    config=PipelineConfig(fps=12, export_gif=True, export_json=True),
)

print(f"Atlas saved to: {result.atlas_path}")
print(f"Manifest saved to: {result.manifest_path}")
print(f"Preview GIF: {result.gif_path}")
```

---

## 4. Action Catalog & Motion Kinematics

PyActionSprite provides mathematically defined, phase-parameterized kinematic action trajectories ($t \in [0, 1]$):

| Action | ActionType | Motion Style | Standard Frames | Looping | Key Kinematic Characteristics |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Run** | `run` | High-energy stride | 6, 8, 12 | **Yes** | Antiphase leg swing ($\pm 45^\circ$), dual-bounce root translation ($2\times$ stride rate), dynamic forward torso lean ($10^\circ$). |
| **Jump** | `jump` | Acrobatic leap | 6, 8, 10 | **No** | 4-stage trajectory: anticipation crouch ($0\%-20\%$), explosive takeoff ($20\%-50\%$), apex hang ($50\%-75\%$), and landing impact ($75\%-100\%$). |
| **Walk** | `walk` | Casual stride | 6, 8, 12 | **Yes** | Moderate leg oscillation ($\pm 25^\circ$), synchronized arm counter-swing, heel-to-toe contact roll, subtle vertical sway. |
| **Idle** | `idle` | Breathing stance | 4, 6, 8 | **Yes** | Rhythmic torso breathing expansion (2–4 px amplitude), subtle arm/head micro-sway. |
| **Attack** | `attack` | Melee strike | 6, 8 | **No** | Windup anticipation, high-velocity forward strike extension, elastic recovery. |
| **Dash** | `dash` | High-speed burst | 4, 6, 8 | **No** | Aggressive forward torso tilt ($25^\circ$), low crouching root offset, trailing arm drag. |
| **Hurt** | `hurt` | Hit reaction | 4, 6 | **No** | Backward torso recoil, head compression, arms flailing upward, staggered recovery. |

---

## 5. Interactive Web Studio (Gradio)

Launch the web studio with:

```powershell
pyactionsprite-web --port 7860
```

### Studio Features & Controls

```
┌─────────────────────────────────┬──────────────────────────────────────────┐
│         INPUT & CONTROLS        │            ANIMATION PLAYER              │
│                                 │                                          │
│  [ Upload Character Image ]     │  [ Tab: Interactive Player ]             │
│  Action: [ Run       ▼ ]        │  ┌────────────────────────────────────┐  │
│  Frames: [ 8           ]        │  │                                    │  │
│  FPS:    [ 12          ]        │  │         (Active Frame Preview)     │  │
│  Layout: [ Horizontal  ▼ ]      │  │                                    │  │
│                                 │  └────────────────────────────────────┘  │
│  ⚙️ Advanced Settings:           │  Frame Scrubber: [===|================]  │
│  [x] Squash & Stretch (6.2)     │  [x] Enable 3-Tier Onion-Skinning (6.5)  │
│  [x] Ground Anchoring (6.1)     │                                          │
│  [x] Anti-Edge Refinement       │  [ Tab: Animated Preview GIF ]           │
│  Manifest: [ Godot 4   ▼ ]      │  [ Tab: Packed Atlas PNG (6.3) ]         │
│                                 ├──────────────────────────────────────────┤
│  [ ⚡ Generate Sprite Animation ]│  📦 EXPORTED DOWNLOADS                   │
│                                 │  [ Sprite Sheet ]   [ Frames ZIP ]       │
│  Status: ✅ Ready               │  [ Manifest JSON]   [ Preview GIF]       │
└─────────────────────────────────┴──────────────────────────────────────────┘
```

1. **Character Upload:** Drag and drop any `.png`, `.jpg`, or `.webp` character. If the image has a solid background, PyReBack will automatically isolate the foreground.
2. **Action & Parameter Sliders:**
   - **Action Kinematics:** Select target motion (`run`, `jump`, `walk`, `idle`, `attack`, `dash`, `hurt`).
   - **Number of Frames ($N$):** Select between 2 and 24 frames.
   - **Playback FPS:** Adjust playback speed from 4 to 30 frames per second.
   - **Atlas Layout:** Choose `horizontal_strip`, `grid`, `vertical_strip`, or `individual_frames`.
3. **Advanced Controls Accordion:**
   - **Manifest Schema:** Select target engine (`generic`, `godot`, `unity`, `phaser`).
   - **Squash & Stretch (Feature 6.2):** Toggles volume-preserving secondary dynamics.
   - **Ground Baseline Anchoring (Feature 6.1):** Stabilizes foot contact against vertical flutter.
   - **PyReBack Anti-Edge Refinement:** Applies guided filter alpha smoothing and color despill.
4. **Interactive Frame Scrubber & Player:**
   - Drag the slider to scrub through generated frames from $0$ to $N-1$.
   - Toggle **3-Tier Onion-Skinning (Feature 6.5)** to inspect motion registration: previous frame appears in **semi-transparent Red/Orange**, while the upcoming frame appears in **semi-transparent Cyan/Blue**.
5. **One-Click Export Downloads:**
   - Download the packed **Atlas PNG**.
   - Download all frames bundled as a **ZIP archive**.
   - Download the target engine **Manifest JSON**.
   - Download the looping **Animated GIF**.

---

## 6. Command-Line Interface (CLI) Reference

The `pyactionsprite` CLI provides complete control over single-file and batch processing workflows.

### Command Syntax

```powershell
pyactionsprite [OPTIONS]
```

### Full Options & Flags

| Flag | Short | Default | Allowed Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--input` | `-i` | *(Required)* | File, Directory, or Glob | Source character image, directory of images, or wildcard pattern (`assets/*.png`). |
| `--action` | `-a` | `run` | `run`, `jump`, `walk`, `idle`, `attack`, `dash`, `hurt` | Target animation kinematics to generate. |
| `--frames` | `-n` | `8` | `2` to `64` | Total animation frames to generate. |
| `--layout` | `-l` | `horizontal_strip` | `horizontal_strip`, `grid`, `vertical_strip`, `individual_frames` | Output sprite sheet organization (Feature 6.3). |
| `--manifest` | `-m` | `generic` | `generic`, `godot`, `unity`, `phaser` | Target game engine metadata schema (Feature 6.4). |
| `--output` | `-o` | `None` (auto) | File path or folder | Target destination for atlas PNG (or output folder in batch mode). |
| `--fps` | | `12` | `1` to `60` | Target playback framerate. |
| `--squash` / `--no-squash` | | `--squash` | Boolean | Enable/disable volume-preserving squash & stretch (Feature 6.2). |
| `--anchor` / `--no-anchor` | | `--anchor` | Boolean | Enable/disable ground-contact baseline anchoring (Feature 6.1). |
| `--margin` | | `10` | $\ge 0$ | Bottom floor baseline margin in pixels. |
| `--export-frames` | | `False` | Boolean | Export individual `frame_000.png` files alongside atlas. |
| `--export-gif` / `--no-export-gif` | | `--export-gif`| Boolean | Generate transparent animated preview GIF. |
| `--export-json` / `--no-export-json` | | `--export-json`| Boolean | Generate engine manifest JSON. |
| `--clean-input` | | `None` (auto) | Boolean | Force PyReBack background removal on input image. |
| `--refine-edges` | | `True` | Boolean | Apply guided filter alpha smoothing and color despill. |
| `--batch` | | `False` | Boolean | Force batch processing mode for directory or glob inputs. |
| `--quiet` | `-q` | `False` | Flag | Suppress banners, progress bars, and table summaries. |
| `--verbose` | | `False` | Flag | Display detailed error tracebacks. |
| `--version` | | | Flag | Display PyActionSprite version information. |
| `--help` | `-h` | | Flag | Display CLI help menu. |

---

### Practical CLI Recipes

#### 1. Standard Run Cycle (Godot 4)
```powershell
pyactionsprite -i examples/fox_after.png -a run -n 8 -m godot -o output/fox_run.png
```

#### 2. Jump Action with Grid Atlas for Unity
```powershell
pyactionsprite -i examples/fox_after.png -a jump -n 6 -l grid -m unity -o output/fox_jump.png
```

#### 3. Retro 4-Frame Walk Cycle with Individual Frames Dumped
```powershell
pyactionsprite -i character.png -a walk -n 4 --export-frames -o output/hero_walk.png
```

#### 4. Batch Processing an Entire Directory of Characters
```powershell
pyactionsprite -i "assets/characters/*.png" -a run -n 8 -o "output/sprites/"
```

#### 5. Headless Automation / Scripting (Quiet Mode)
```powershell
pyactionsprite -i hero.png -a attack -n 8 -q -o build/hero_attack.png
```

---

## 7. Python API Reference

PyActionSprite provides a clean, modular API with strict type validation.

### Architecture Imports

```python
from py_action_sprite import (
    ActionSpritePipeline,
    ActionType,
    AtlasLayout,
    ManifestFormat,
    PipelineConfig,
    SquashStretchConfig,
)
```

### Complete Pipeline Generation Example

```python
from pathlib import Path
from py_action_sprite import (
    ActionSpritePipeline,
    ActionType,
    AtlasLayout,
    ManifestFormat,
    PipelineConfig,
)

# 1. Initialize the orchestrator service
pipeline = ActionSpritePipeline()

# 2. Configure pipeline parameters
config = PipelineConfig(
    action=ActionType.RUN,
    number_of_frames=8,
    layout=AtlasLayout.HORIZONTAL_STRIP,
    manifest_format=ManifestFormat.GODOT_4,
    fps=12,
    ground_alignment=True,
    squash_stretch=True,
    margin=10,
    export_frames=True,
    export_gif=True,
    export_json=True,
)

# 3. Generate animation assets
result = pipeline.generate(
    input_image="examples/fox_after.png",
    output_path="output/fox_run_atlas.png",
    config=config,
)

# 4. Access output metadata
print(f"Atlas PNG:     {result.atlas_path}")
print(f"Manifest JSON: {result.manifest_path}")
print(f"Preview GIF:   {result.gif_path}")
print(f"Total Frames:  {len(result.frames)}")

for idx, frame in enumerate(result.frames):
    print(f"Frame {idx}: size={frame.image.size}, baseline_y={frame.baseline_offset_y}")
```

### Customizing Secondary Dynamics (Squash & Stretch)

```python
from py_action_sprite.domain.models import SquashStretchConfig

custom_squash = SquashStretchConfig(
    enabled=True,
    max_stretch=1.20,       # 20% vertical stretch on jump launch
    max_squash=0.80,        # 20% vertical squash on landing
    preserve_volume=True,   # Strict sx * sy = 1.0 constraint
)

result = pipeline.generate(
    input_image="examples/fox_after.png",
    action=ActionType.JUMP,
    number_of_frames=6,
    squash_stretch_config=custom_squash,
)
```

---

## 8. Advanced Engine Features

### 8.1 Ground-Contact Baseline Anchoring (Feature 6.1)

In 2D platformers and action games, characters with oscillating legs frequently exhibit visual "foot jitter" or slide up and down if the bounding canvas changes size per frame.

**The Solution:**
1. The `GroundAnchor` engine scans the lower $30\%$ of the character's alpha mask to detect the dynamic lowest ground-contact point $(x_{\text{foot}}, y_{\text{foot}})$.
2. For ground actions (`run`, `walk`), each frame $k$ is translated so that its contact foot firmly touches the baseline floor:
   $$Y_{\text{contact}} = H_{\text{canvas}} - \text{margin}$$
3. For airborne actions (`jump`), a virtual ground line $Y_0$ is maintained: anticipation and landing impacts clamp firmly to $Y_0$, while apex elevation frames are allowed natural vertical clearance.

---

### 8.2 Squash & Stretch Secondary Physics (Feature 6.2)

PyActionSprite implements classic hand-drawn animation physics via volume-preserving scaling:

$$\text{Volume Preservation: } s_x(t) \cdot s_y(t) = 1.0 \implies s_x(t) = \frac{1}{s_y(t)}$$

* **Jump Anticipation ($0 \le t < 0.2$):** $s_y = 0.88, s_x = 1.14$ (crouching tension).
* **Takeoff Launch ($0.2 \le t < 0.5$):** $s_y = 1.15, s_x = 0.87$ (explosive elongation).
* **Apex Hang ($0.5 \le t < 0.75$):** $s_y = 1.02, s_x = 0.98$ (weightless relaxation).
* **Landing Cushion ($0.75 \le t \le 1.0$):** $s_y = 0.82, s_x = 1.22$ (ground impact shock absorption).
* **Run Stride Foot-Strike:** Subtle $4\%$ vertical compression when the lead foot hits the floor.

---

### 8.3 Multi-Layout Sprite Sheet Packing (Feature 6.3)

PyActionSprite supports four output packing layouts:

| Layout Mode | Dimension Formula | Best Used For |
| :--- | :--- | :--- |
| **`horizontal_strip`** | Width = $N \times W$, Height = $H$ | 2D platformers, sprite sheet cutters, Godot SpriteFrames. |
| **`grid`** | Cols = $\lceil\sqrt{N}\rceil$, Rows = $\lceil N/C \rceil$ | Square GPU textures (e.g. $1024 \times 1024$), Unity Atlas, Phaser. |
| **`vertical_strip`** | Width = $W$, Height = $N \times H$ | Vertical scrolling engines, mobile sprite viewers. |
| **`individual_frames`** | Separate $W \times H$ PNGs | Manual editing in Photoshop, Aseprite, or custom asset pipelines. |

---

### 8.4 Game Engine Manifest Exporters (Feature 6.4)

PyActionSprite exports game-ready JSON metadata tailored to each engine's requirements:

#### Godot 4 (`godot`)
```json
{
  "animations": [
    {
      "name": "run",
      "speed": 12.0,
      "loop": true,
      "frames": [
        {"x": 0, "y": 0, "w": 256, "h": 384, "duration": 1.0},
        {"x": 256, "y": 0, "w": 256, "h": 384, "duration": 1.0}
      ]
    }
  ]
}
```

#### Unity Sprite Atlas (`unity`)
```json
{
  "textures": [
    {
      "image": "fox_run_atlas.png",
      "size": {"w": 2048, "h": 384},
      "sprites": [
        {
          "name": "frame_000",
          "rect": {"x": 0, "y": 0, "width": 256, "height": 384},
          "pivot": {"x": 0.5, "y": 0.05},
          "border": {"left": 0, "bottom": 0, "right": 0, "top": 0}
        }
      ]
    }
  ]
}
```

#### Phaser 3 / PixiJS (`phaser`)
```json
{
  "textures": [
    {
      "image": "fox_run_atlas.png",
      "size": {"w": 2048, "h": 384},
      "frames": [
        {
          "filename": "frame_000.png",
          "frame": {"x": 0, "y": 0, "w": 256, "h": 384},
          "rotated": false,
          "trimmed": false,
          "spriteSourceSize": {"x": 0, "y": 0, "w": 256, "h": 384},
          "sourceSize": {"w": 256, "h": 384},
          "pivot": {"x": 0.5, "y": 0.95}
        }
      ]
    }
  ]
}
```

---

### 8.5 Interactive 3-Tier Onion-Skinning (Feature 6.5)

To aid game artists in inspecting frame registration, PyActionSprite includes a professional 3-tier onion skinning compositor:

$$I_{\text{composite}} = \alpha_{\text{prev}} \cdot \mathbf{M}_{\text{red}} I_{k-1} + \alpha_{\text{curr}} \cdot I_k + \alpha_{\text{next}} \cdot \mathbf{M}_{\text{blue}} I_{k+1}$$

* $\mathbf{M}_{\text{red}}$: Warm Red/Orange tint applied to the preceding frame ($\alpha = 0.35$).
* $I_k$: Full-color current frame ($\alpha = 1.00$).
* $\mathbf{M}_{\text{blue}}$: Cool Cyan/Blue tint applied to the succeeding frame ($\alpha = 0.35$).

Accessible directly in the **Interactive Web Studio** by checking the onion-skin toggle.

---

## 9. Input Art Best Practices & PyReBack Integration

For optimal rigging and deformation results, follow these art guidelines:

1. **Resolution:** 256x256 to 1024x1024 px is ideal.
2. **Pose:** Neutral upright pose, slight 3/4 side view or side profile works best for platformer sprites (`run`, `walk`).
3. **Limb Separation:** Arms and legs that do not completely blend into the torso produce the most expressive joint estimation.
4. **Transparency & PyReBack:**
   - If your character is already cut out with a transparent alpha channel, PyActionSprite uses it immediately.
   - If your character has a solid white, black, or complex background, PyReBack will isolate the foreground automatically with SOTA neural matting (`BiRefNet`/`ISNet`).
   - Every generated frame passes through **3-tier anti-edge refinement**:
     - Fast guided filter alpha boundary smoothing.
     - 1px morphological border trimming to eliminate dark edge halos.
     - Euclidean distance transform color decontamination (despill).

---

## 10. Troubleshooting & FAQ

### Q: Why does my character look slightly stretched or squashed?
**A:** Squash and stretch secondary physics (Feature 6.2) is enabled by default. If your character is a rigid mechanical entity (e.g., a robot or metal tank), disable it using `--no-squash` in the CLI or uncheck the squash checkbox in the Web Studio.

### Q: The feet are floating above the ground in my game engine.
**A:** Check your ground baseline margin. The default margin is 10 pixels (`--margin 10`). Adjust `--margin 0` if you want the feet to touch the very bottom pixel of the frame bounding box.

### Q: Can I run PyActionSprite on CPU without a GPU?
**A:** **Yes.** PyActionSprite's primary procedural rigging engine has zero external neural network dependencies and executes in < 200ms on standard CPUs.

### Q: How do I export loose frames instead of a single sprite sheet?
**A:** Use `--layout individual_frames` or pass `--export-frames` to save `frame_000.png` through `frame_00N.png`. In the Web Studio, click the **Individual Frames (.ZIP)** download button.

---

*PyActionSprite is built with Feature-First Clean Architecture and strict Test-Driven Development.*

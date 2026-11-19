"""ComfyUI Animation Engine backend implementing IAnimationEngine interface."""

import io
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from py_action_sprite.core.actions.base import BaseKinematicAction
from py_action_sprite.core.engines.base import IAnimationEngine
from py_action_sprite.core.engines.comfyui.client import ComfyUIClient
from py_action_sprite.core.engines.comfyui.workflow import ComfyUIWorkflowBuilder
from py_action_sprite.core.motion.openpose_renderer import OpenPoseRenderer
from py_action_sprite.core.postprocess.pyreback_bridge import PyReBackBridge
from py_action_sprite.core.rigging import build_rig
from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.exceptions import ComfyUIError
from py_action_sprite.domain.models import (
    ComfyUIConfig,
    Frame,
    PoseTransform,
    RigModel,
    SquashStretchConfig,
)


class ComfyUIEngine(IAnimationEngine):
    """Generative animation engine powered by local ComfyUI (SD 1.5 + ControlNet OpenPose + IP-Adapter)."""

    def __init__(
        self,
        config: Optional[ComfyUIConfig] = None,
        client: Optional[ComfyUIClient] = None,
        workflow_builder: Optional[ComfyUIWorkflowBuilder] = None,
        openpose_renderer: Optional[OpenPoseRenderer] = None,
        pyreback_bridge: Optional[PyReBackBridge] = None,
    ) -> None:
        """Initialize ComfyUI animation engine with configurable bridge components."""
        self.config = config if config is not None else ComfyUIConfig()
        self.client = client if client is not None else ComfyUIClient(server_address=self.config.server_address)
        self.workflow_builder = (
            workflow_builder if workflow_builder is not None else ComfyUIWorkflowBuilder(self.config)
        )
        self.openpose_renderer = openpose_renderer if openpose_renderer is not None else OpenPoseRenderer()
        self.pyreback_bridge = pyreback_bridge if pyreback_bridge is not None else PyReBackBridge()

    @property
    def name(self) -> str:
        """Engine identifier."""
        return "comfyui"

    def deform_mesh(self, rig: RigModel, pose: PoseTransform) -> np.ndarray:
        """ComfyUI engine performs generative diffusion synthesis; returns base mesh vertices if present."""
        if rig.vertices is not None:
            return rig.vertices.copy()
        return np.zeros((0, 2), dtype=np.float32)

    def _normalize_image_to_pil(self, image: Union[np.ndarray, Image.Image, Path, str]) -> Image.Image:
        """Convert input image into PIL RGBA format."""
        if isinstance(image, (str, Path)):
            img = Image.open(image)
        elif isinstance(image, np.ndarray):
            if image.ndim == 2:
                img = Image.fromarray(image, mode="L")
            elif image.shape[2] == 3:
                img = Image.fromarray(image, mode="RGB")
            else:
                img = Image.fromarray(image, mode="RGBA")
        elif isinstance(image, Image.Image):
            img = image
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        return img.convert("RGBA") if img.mode != "RGBA" else img

    def render_frame(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        rig: RigModel,
        pose: PoseTransform,
        canvas_size: Optional[Tuple[int, int]] = None,
        frame_index: int = 0,
        duration_ms: float = 83.33,
    ) -> Frame:
        """Render a single frame by delegating to render_animation."""
        frames = self.render_animation(
            image=image,
            action="idle",
            number_of_frames=2,
            rig=rig,
            canvas_size=canvas_size,
        )
        target_frame = (
            frames[0]
            if frames
            else Frame(index=frame_index, image=np.zeros((64, 64, 4), dtype=np.uint8), duration_ms=duration_ms)
        )
        target_frame.index = frame_index
        target_frame.duration_ms = duration_ms
        return target_frame

    def render_animation(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        action: Union[ActionType, str, BaseKinematicAction],
        number_of_frames: int = 8,
        rig: Optional[RigModel] = None,
        canvas_size: Optional[Tuple[int, int]] = None,
        fps: int = 12,
        squash_stretch: bool = True,
        squash_config: Optional[SquashStretchConfig] = None,
    ) -> List[Frame]:
        """Generate a complete multi-frame animation sequence using ComfyUI."""
        if number_of_frames < 2:
            raise ValueError(f"number_of_frames must be >= 2, got {number_of_frames}")

        # 0. Check connection before attempting generation
        if not self.client.check_health(timeout=2.0):
            raise ComfyUIError(
                f"Could not connect to ComfyUI at '{self.client.base_url}'. "
                "Ensure ComfyUI is running (e.g., 'python main.py --listen 127.0.0.1 --port 8188') "
                "or update the server address in configuration."
            )

        pil_image = self._normalize_image_to_pil(image)
        orig_w, orig_h = pil_image.size

        # Resolve output cell size requested by caller
        if canvas_size is not None:
            cell_w, cell_h = canvas_size
        else:
            cell_w, cell_h = orig_w, orig_h

        # Compute optimal internal diffusion resolution (multiples of 8, within SD 1.5 performance bounds)
        target_cell_max = getattr(self.config, "target_cell_size", 192)
        max_dim = max(orig_w, orig_h)
        if max_dim > target_cell_max:
            scale = float(target_cell_max) / float(max_dim)
            diff_w = max(64, int(round(orig_w * scale / 8.0)) * 8)
            diff_h = max(64, int(round(orig_h * scale / 8.0)) * 8)
        else:
            diff_w = max(64, (orig_w // 8) * 8)
            diff_h = max(64, (orig_h // 8) * 8)

        # Resolve or build rig
        character_rig = rig if rig is not None else build_rig(pil_image)

        # 1. Render OpenPose strip scaled to internal diffusion dimensions
        openpose_strip = self.openpose_renderer.render_action_strip(
            rig=character_rig,
            action=action,
            number_of_frames=number_of_frames,
            frame_size=(diff_w, diff_h),
        )
        pose_strip_bytes = self.openpose_renderer.to_bytes(openpose_strip, format="PNG")

        # 2. Serialize reference character (downscale to max 512 for optimal CLIP-Vision encoding if larger)
        ref_image = pil_image
        if max(ref_image.width, ref_image.height) > 512:
            ref_scale = 512.0 / max(ref_image.width, ref_image.height)
            ref_image = ref_image.resize(
                (int(round(ref_image.width * ref_scale)), int(round(ref_image.height * ref_scale))),
                Image.Resampling.LANCZOS,
            )
        ref_buf = io.BytesIO()
        ref_image.save(ref_buf, format="PNG")
        ref_image_bytes = ref_buf.getvalue()

        # 3. Upload assets to ComfyUI
        timestamp = int(time.time() * 1000)
        action_name = action.value if hasattr(action, "value") else str(action)
        ref_filename = f"pyaction_ref_{timestamp}.png"
        pose_filename = f"pyaction_pose_{timestamp}.png"

        uploaded_ref = self.client.upload_image(ref_image_bytes, filename=ref_filename)
        uploaded_pose = self.client.upload_image(pose_strip_bytes, filename=pose_filename)

        # 4. Build and dispatch workflow prompt
        total_width = diff_w * number_of_frames
        total_height = diff_h

        workflow = self.workflow_builder.build(
            ref_image_name=uploaded_ref,
            pose_strip_name=uploaded_pose,
            width=total_width,
            height=total_height,
            action_name=action_name,
        )

        generated_bytes = self.client.generate_and_fetch(
            workflow=workflow,
            timeout=self.config.timeout_seconds,
        )

        # 5. Decode generated strip
        generated_strip_pil = Image.open(io.BytesIO(generated_bytes))
        if generated_strip_pil.mode != "RGB":
            generated_strip_pil = generated_strip_pil.convert("RGB")
        generated_np = np.array(generated_strip_pil)

        # Ensure height and total width match expectations
        gen_h, gen_w = generated_np.shape[:2]
        slice_w = gen_w // number_of_frames

        # 6. Slice strip into individual frames and remove background with PyReBack
        frames: List[Frame] = []
        duration_ms = 1000.0 / float(fps)

        for k in range(number_of_frames):
            cell_rgb = generated_np[:, k * slice_w : (k + 1) * slice_w, :]
            # Remove background and isolate RGBA foreground
            clean_rgba_pil = self.pyreback_bridge.remove_input_background(cell_rgb)
            if clean_rgba_pil.size != (cell_w, cell_h):
                clean_rgba_pil = clean_rgba_pil.resize((cell_w, cell_h), Image.Resampling.LANCZOS)

            frame_rgba = np.array(clean_rgba_pil)
            frames.append(
                Frame(
                    index=k,
                    image=frame_rgba,
                    duration_ms=duration_ms,
                )
            )

        return frames

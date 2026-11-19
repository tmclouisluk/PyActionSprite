"""OnionSkinRenderer: Multi-frame Onion-Skinning Overlay Engine (Phase 10 / Feature 6.5).

Implements 3-tier onion-skinning for game animators and artists:
- Previous Frame: Tinted Red/Orange with 35% opacity (M_red).
- Current Frame: Full color reference at 100% opacity.
- Next Frame: Tinted Cyan/Blue with 35% opacity (M_blue).

Formula:
    I_composite = alpha_prev * M_red(I_{k-1}) + alpha_curr * I_k + alpha_next * M_blue(I_{k+1})
"""

from typing import Any, List, Optional, Tuple, Union
import numpy as np
from PIL import Image

from py_action_sprite.domain.exceptions import ConfigurationError
from py_action_sprite.domain.models import Frame, SpriteAtlas


# Standard sRGB luminance weights
LUM_R = 0.299
LUM_G = 0.587
LUM_B = 0.114

# Red/Orange Color Matrix:
# Row 0 (Red): Full luminance brightness (1.0 * L)
# Row 1 (Green): 35% luminance (orange hue, 0.35 * L)
# Row 2 (Blue): Zero blue (0.0)
RED_ORANGE_MATRIX: np.ndarray = np.array(
    [
        [LUM_R, LUM_G, LUM_B],
        [0.35 * LUM_R, 0.35 * LUM_G, 0.35 * LUM_B],
        [0.0, 0.0, 0.0],
    ],
    dtype=np.float32,
)

# Cyan/Blue Color Matrix:
# Row 0 (Red): Zero red (0.0)
# Row 1 (Green): 70% luminance (cyan hue, 0.70 * L)
# Row 2 (Blue): Full luminance brightness (1.0 * L)
CYAN_BLUE_MATRIX: np.ndarray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.70 * LUM_R, 0.70 * LUM_G, 0.70 * LUM_B],
        [LUM_R, LUM_G, LUM_B],
    ],
    dtype=np.float32,
)


class OnionSkinRenderer:
    """3-Tier Onion-Skinning Compositor for motion debugging and animation scrubbing."""

    def __init__(
        self,
        prev_opacity: float = 0.35,
        curr_opacity: float = 1.0,
        next_opacity: float = 0.35,
        prev_matrix: Optional[np.ndarray] = None,
        next_matrix: Optional[np.ndarray] = None,
        blend_mode: str = "over",
    ) -> None:
        """Initialize OnionSkinRenderer.

        Args:
            prev_opacity: Alpha opacity for previous frame ghost (default 0.35).
            curr_opacity: Alpha opacity for current reference frame (default 1.0).
            next_opacity: Alpha opacity for next frame ghost (default 0.35).
            prev_matrix: 3x3 color transform matrix for previous frame (defaults to Red/Orange).
            next_matrix: 3x3 color transform matrix for next frame (defaults to Cyan/Blue).
            blend_mode: Blending method ('over' for layered alpha composite, 'direct' for linear formula).
        """
        for name, val in [
            ("prev_opacity", prev_opacity),
            ("curr_opacity", curr_opacity),
            ("next_opacity", next_opacity),
        ]:
            if val < 0.0 or val > 1.0:
                raise ConfigurationError(
                    f"{name} must be in range [0.0, 1.0], got {val}"
                )

        if blend_mode not in ("over", "direct"):
            raise ConfigurationError(
                f"Unsupported blend_mode '{blend_mode}'. Expected 'over' or 'direct'."
            )

        self.prev_opacity = float(prev_opacity)
        self.curr_opacity = float(curr_opacity)
        self.next_opacity = float(next_opacity)
        self.prev_matrix = (
            np.array(prev_matrix, dtype=np.float32)
            if prev_matrix is not None
            else RED_ORANGE_MATRIX.copy()
        )
        self.next_matrix = (
            np.array(next_matrix, dtype=np.float32)
            if next_matrix is not None
            else CYAN_BLUE_MATRIX.copy()
        )
        self.blend_mode = blend_mode

    # -----------------------------------------------------------------------
    # Core Tinting & Layer Processing
    # -----------------------------------------------------------------------

    def apply_tint(self, rgb: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        """Apply a 3x3 color transform matrix to an RGB image array.

        Args:
            rgb: Numpy array of shape (H, W, 3) with uint8 or float32 values.
            matrix: 3x3 color matrix.

        Returns:
            Tinted RGB array of shape (H, W, 3) in uint8 [0, 255].
        """
        rgb_float = rgb.astype(np.float32)
        # c_tint = matrix @ c => in matrix multiplication across grid: rgb_float @ matrix.T
        tinted = np.matmul(rgb_float, matrix.T)
        return np.clip(tinted, 0.0, 255.0).astype(np.uint8)

    def prepare_layer(
        self,
        image: Image.Image,
        matrix: Optional[np.ndarray],
        opacity: float,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> Image.Image:
        """Tint image and scale alpha channel for layering.

        Args:
            image: Source PIL Image.
            matrix: Optional 3x3 color tint matrix. If None, original colors are preserved.
            opacity: Opacity multiplier in [0.0, 1.0].
            target_size: Optional uniform canvas size (w, h).

        Returns:
            Prepared RGBA PIL Image.
        """
        rgba = image.convert("RGBA")
        if target_size is not None and rgba.size != target_size:
            rgba = rgba.resize(target_size, Image.Resampling.BILINEAR)

        arr = np.array(rgba)
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3]

        if matrix is not None:
            rgb = self.apply_tint(rgb, matrix)

        scaled_alpha = np.clip(alpha.astype(np.float32) * opacity, 0.0, 255.0).astype(np.uint8)
        layered = np.dstack([rgb, scaled_alpha])
        return Image.fromarray(layered, mode="RGBA")

    # -----------------------------------------------------------------------
    # Frame Sequence Normalization
    # -----------------------------------------------------------------------

    def _normalize_frames(
        self,
        frames: Union[List[Frame], List[Image.Image], List[np.ndarray], SpriteAtlas],
    ) -> List[Image.Image]:
        """Convert input frames sequence into a uniform list of RGBA PIL Images."""
        if isinstance(frames, SpriteAtlas):
            raw_list = [f.image for f in frames.frames]
        elif isinstance(frames, (list, tuple)):
            raw_list = list(frames)
        else:
            raise ConfigurationError(
                f"Unsupported frames container type: {type(frames).__name__}"
            )

        if len(raw_list) == 0:
            raise ConfigurationError("Frames sequence cannot be empty.")

        pil_frames: List[Image.Image] = []
        for i, item in enumerate(raw_list):
            if isinstance(item, Frame):
                pil_frames.append(item.image.convert("RGBA"))
            elif isinstance(item, Image.Image):
                pil_frames.append(item.convert("RGBA"))
            elif isinstance(item, np.ndarray):
                if item.ndim == 2:
                    pil_frames.append(Image.fromarray(item).convert("RGBA"))
                elif item.ndim == 3:
                    if item.shape[2] == 4:
                        pil_frames.append(Image.fromarray(item, mode="RGBA"))
                    elif item.shape[2] == 3:
                        pil_frames.append(Image.fromarray(item, mode="RGB").convert("RGBA"))
                    else:
                        raise ConfigurationError(f"Unsupported numpy frame channels: {item.shape}")
                else:
                    raise ConfigurationError(f"Unsupported numpy frame ndim: {item.ndim}")
            else:
                raise ConfigurationError(
                    f"Frame item at index {i} has unsupported type: {type(item).__name__}"
                )

        return pil_frames

    # -----------------------------------------------------------------------
    # Compositing Methods
    # -----------------------------------------------------------------------

    def render_composite(
        self,
        frames: Union[List[Frame], List[Image.Image], List[np.ndarray], SpriteAtlas],
        current_index: int,
        loop: bool = True,
        prev_opacity: Optional[float] = None,
        curr_opacity: Optional[float] = None,
        next_opacity: Optional[float] = None,
    ) -> Image.Image:
        """Generate a 3-tier onion skin composite for the specified frame index.

        Args:
            frames: Sequence of frames (Frames, PIL Images, numpy arrays, or SpriteAtlas).
            current_index: Index k of the current reference frame.
            loop: Whether the animation loops seamlessly (wraps boundaries).
            prev_opacity: Optional override for previous frame ghost opacity.
            curr_opacity: Optional override for current frame opacity.
            next_opacity: Optional override for next frame ghost opacity.

        Returns:
            RGBA PIL Image of the onion-skin composite.
        """
        pil_frames = self._normalize_frames(frames)
        num_frames = len(pil_frames)

        if current_index < 0 or current_index >= num_frames:
            raise IndexError(
                f"Frame index {current_index} out of range [0, {num_frames - 1}]."
            )

        p_op = float(prev_opacity) if prev_opacity is not None else self.prev_opacity
        c_op = float(curr_opacity) if curr_opacity is not None else self.curr_opacity
        n_op = float(next_opacity) if next_opacity is not None else self.next_opacity

        # Determine previous and next frame indices
        if num_frames == 1:
            prev_idx: Optional[int] = None
            next_idx: Optional[int] = None
        elif loop:
            prev_idx = (current_index - 1) % num_frames
            next_idx = (current_index + 1) % num_frames
        else:
            prev_idx = (current_index - 1) if current_index > 0 else None
            next_idx = (current_index + 1) if current_index < num_frames - 1 else None

        curr_img = pil_frames[current_index]
        target_size = curr_img.size

        # Prepare individual layers
        curr_layer = self.prepare_layer(curr_img, matrix=None, opacity=c_op, target_size=target_size)

        prev_layer = (
            self.prepare_layer(pil_frames[prev_idx], matrix=self.prev_matrix, opacity=p_op, target_size=target_size)
            if prev_idx is not None
            else None
        )

        next_layer = (
            self.prepare_layer(pil_frames[next_idx], matrix=self.next_matrix, opacity=n_op, target_size=target_size)
            if next_idx is not None
            else None
        )

        # -------------------------------------------------------------------
        # Mode A: Layered Alpha Composite ("over")
        # Base: Previous ghost (Red) -> Next ghost (Cyan) -> Current (Full color)
        # -------------------------------------------------------------------
        if self.blend_mode == "over":
            canvas = Image.new("RGBA", target_size, (0, 0, 0, 0))
            if prev_layer is not None:
                canvas = Image.alpha_composite(canvas, prev_layer)
            if next_layer is not None:
                canvas = Image.alpha_composite(canvas, next_layer)
            canvas = Image.alpha_composite(canvas, curr_layer)
            return canvas

        # -------------------------------------------------------------------
        # Mode B: Direct Linear Combination ("direct")
        # I_composite = alpha_prev * M_red(I_{k-1}) + alpha_curr * I_k + alpha_next * M_blue(I_{k+1})
        # -------------------------------------------------------------------
        layers = []
        if prev_layer is not None:
            layers.append(np.array(prev_layer, dtype=np.float32))
        layers.append(np.array(curr_layer, dtype=np.float32))
        if next_layer is not None:
            layers.append(np.array(next_layer, dtype=np.float32))

        # Premultiplied alpha accumulation
        h, w = target_size[1], target_size[0]
        accum_rgb = np.zeros((h, w, 3), dtype=np.float32)
        accum_a = np.zeros((h, w), dtype=np.float32)

        for layer in layers:
            rgb = layer[:, :, :3]
            a = layer[:, :, 3] / 255.0
            accum_rgb += rgb * a[:, :, np.newaxis]
            accum_a += a

        clamped_a = np.clip(accum_a, 0.0, 1.0)
        nonzero = clamped_a > 1e-4

        final_rgb = np.zeros((h, w, 3), dtype=np.float32)
        final_rgb[nonzero] = accum_rgb[nonzero] / clamped_a[nonzero, np.newaxis]
        final_rgb = np.clip(final_rgb, 0.0, 255.0).astype(np.uint8)
        final_a = (clamped_a * 255.0).astype(np.uint8)

        final_arr = np.dstack([final_rgb, final_a])
        return Image.fromarray(final_arr, mode="RGBA")

    def render_sequence(
        self,
        frames: Union[List[Frame], List[Image.Image], List[np.ndarray], SpriteAtlas],
        loop: bool = True,
        **kwargs: Any,
    ) -> List[Image.Image]:
        """Render onion skin composites for every frame in the sequence.

        Args:
            frames: Sequence of frames.
            loop: Whether the animation loops seamlessly.
            **kwargs: Extra arguments forwarded to render_composite.

        Returns:
            List of RGBA PIL Images of identical length to the input sequence.
        """
        pil_frames = self._normalize_frames(frames)
        return [
            self.render_composite(pil_frames, current_index=i, loop=loop, **kwargs)
            for i in range(len(pil_frames))
        ]

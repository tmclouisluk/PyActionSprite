"""Multi-Layout Atlas Packer & Exporter (Feature 6.3).

Packs individual rendered character animation frames into engine-ready PNG
sprite sheets across multiple layout configurations (Horizontal Strip, Grid Matrix,
Vertical Strip, Individual Frames) with power-of-two texture optimization and
animated preview generation (GIF & WebP).
"""

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from py_action_sprite.domain.enums import ActionType, AtlasLayout, ManifestFormat
from py_action_sprite.domain.exceptions import AtlasPackError
from py_action_sprite.domain.models import Frame, SpriteAtlas


def next_power_of_two(n: int) -> int:
    """Return the smallest power of two greater than or equal to n.

    Args:
        n: Input dimension in pixels (n >= 1).

    Returns:
        Smallest integer 2^p >= n.
    """
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


class ISpritePacker(ABC):
    """Abstract interface defining the sprite sheet packing contract."""

    @abstractmethod
    def pack(
        self,
        frames: Sequence[Union[Frame, Image.Image, np.ndarray]],
        layout: Union[AtlasLayout, str] = AtlasLayout.HORIZONTAL_STRIP,
        frame_size: Optional[Tuple[int, int]] = None,
        padding: int = 0,
        power_of_two: bool = False,
        square_pot: bool = False,
        columns: Optional[int] = None,
        fps: int = 12,
    ) -> SpriteAtlas:
        """Pack an ordered sequence of animation frames into a SpriteAtlas."""
        pass

    @abstractmethod
    def save(
        self,
        atlas: SpriteAtlas,
        output_path: Union[str, Path],
        compress_level: int = 6,
    ) -> Path:
        """Save a SpriteAtlas as a lossless 32-bit RGBA PNG image."""
        pass


class AnimatedPreviewGenerator:
    """Generates animated preview assets (GIF & WebP) with transparent background support."""

    def create_gif(
        self,
        frames: Sequence[Union[Frame, Image.Image, np.ndarray]],
        output_path: Union[str, Path],
        fps: int = 12,
        loop: int = 0,
    ) -> Path:
        """Export an animated .gif preview with transparency.

        Args:
            frames: Sequence of Frames, PIL Images, or RGBA numpy arrays.
            output_path: Destination path for the .gif file.
            fps: Frame rate for playback (fps >= 1).
            loop: Loop count (0 for infinite loop).

        Returns:
            Path to the saved animated GIF.

        Raises:
            AtlasPackError: If frames are empty or FPS is invalid.
        """
        if not frames:
            raise AtlasPackError("Cannot create animated GIF from empty frames sequence")
        if fps <= 0:
            raise AtlasPackError(f"FPS (fps) must be positive, got {fps}")

        pil_frames = self._normalize_to_pil(frames)
        duration_ms = int(round(1000.0 / fps))

        # Convert RGBA frames to transparent palette-mode GIF frames
        gif_frames = self._prepare_gif_frames(pil_frames)

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            gif_frames[0].save(
                out_path,
                format="GIF",
                save_all=True,
                append_images=gif_frames[1:] if len(gif_frames) > 1 else [],
                duration=duration_ms,
                loop=loop,
                transparency=255,
                disposal=2,  # Clear frame before next to prevent ghosting
            )
        except Exception as e:
            raise AtlasPackError(f"Failed to export animated GIF to {out_path}: {e}") from e

        return out_path

    def create_webp(
        self,
        frames: Sequence[Union[Frame, Image.Image, np.ndarray]],
        output_path: Union[str, Path],
        fps: int = 12,
        loop: int = 0,
    ) -> Path:
        """Export an animated .webp preview with full 8-bit alpha transparency.

        Args:
            frames: Sequence of Frames, PIL Images, or RGBA numpy arrays.
            output_path: Destination path for the .webp file.
            fps: Frame rate for playback (fps >= 1).
            loop: Loop count (0 for infinite loop).

        Returns:
            Path to the saved animated WebP.

        Raises:
            AtlasPackError: If frames are empty or FPS is invalid.
        """
        if not frames:
            raise AtlasPackError("Cannot create animated WebP from empty frames sequence")
        if fps <= 0:
            raise AtlasPackError(f"FPS (fps) must be positive, got {fps}")

        pil_frames = self._normalize_to_pil(frames)
        duration_ms = int(round(1000.0 / fps))

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            pil_frames[0].save(
                out_path,
                format="WEBP",
                save_all=True,
                append_images=pil_frames[1:] if len(pil_frames) > 1 else [],
                duration=duration_ms,
                loop=loop,
                lossless=True,
                quality=100,
                method=6,
            )
        except Exception as e:
            raise AtlasPackError(f"Failed to export animated WebP to {out_path}: {e}") from e

        return out_path

    def _normalize_to_pil(
        self,
        frames: Sequence[Union[Frame, Image.Image, np.ndarray]],
    ) -> List[Image.Image]:
        """Convert any input frame representation into PIL RGBA Images."""
        pil_images = []
        for f in frames:
            if isinstance(f, Frame):
                pil_images.append(f.to_pil())
            elif isinstance(f, Image.Image):
                pil_images.append(f.convert("RGBA") if f.mode != "RGBA" else f)
            elif isinstance(f, np.ndarray):
                if f.ndim == 2:
                    pil_images.append(Image.fromarray(f).convert("RGBA"))
                elif f.shape[2] == 3:
                    pil_images.append(Image.fromarray(f).convert("RGBA"))
                else:
                    pil_images.append(Image.fromarray(f, mode="RGBA"))
            else:
                raise AtlasPackError(f"Unsupported frame item type: {type(f)}")
        return pil_images

    def _prepare_gif_frames(self, pil_frames: List[Image.Image]) -> List[Image.Image]:
        """Convert RGBA frames into palette-indexed frames with transparency index 255."""
        gif_frames = []
        for img in pil_frames:
            rgba = img.convert("RGBA")
            alpha = rgba.getchannel("A")
            # Mask transparent pixels (alpha <= 128 is treated as transparent)
            mask = Image.eval(alpha, lambda a: 255 if a <= 128 else 0)

            # Composite over white for palette calculation
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=alpha)

            # Quantize to 255 colors, leaving slot 255 for transparency
            p_img = bg.convert("P", palette=Image.Palette.ADAPTIVE, colors=255)
            # Paste transparency index 255 into transparent regions
            p_img.paste(255, mask=mask)
            p_img.info["transparency"] = 255
            gif_frames.append(p_img)
        return gif_frames


class AtlasPacker(ISpritePacker):
    """Multi-Layout Sprite Sheet Atlas Packer (Feature 6.3).

    Supports Horizontal Strip, Grid Matrix, Vertical Strip, and Individual Frames
    with power-of-two GPU texture optimization.
    """

    def __init__(self) -> None:
        self._preview_generator = AnimatedPreviewGenerator()
        from py_action_sprite.core.packer.manifest import ManifestGenerator
        self._manifest_generator = ManifestGenerator()

    def pack(
        self,
        frames: Sequence[Union[Frame, Image.Image, np.ndarray]],
        layout: Union[AtlasLayout, str] = AtlasLayout.HORIZONTAL_STRIP,
        frame_size: Optional[Tuple[int, int]] = None,
        padding: int = 0,
        power_of_two: bool = False,
        square_pot: bool = False,
        columns: Optional[int] = None,
        fps: int = 12,
        manifest_format: Optional[Union[ManifestFormat, str]] = None,
        image_name: Optional[str] = None,
        action: Optional[Union[ActionType, str]] = None,
        **manifest_kwargs: Any,
    ) -> SpriteAtlas:
        """Pack an ordered sequence of animation frames into a single SpriteAtlas.

        Args:
            frames: Sequence of Frame domain models, PIL Images, or numpy arrays.
            layout: AtlasLayout enum or alias ('horizontal_strip', 'grid', 'vertical_strip', 'individual_frames').
            frame_size: Optional uniform (w, h) dimensions to resize/pad each frame.
            padding: Padding in pixels between consecutive frames.
            power_of_two: Whether to pad canvas to the next power-of-two dimensions.
            square_pot: Whether to enforce square dimensions when power_of_two is enabled.
            columns: Optional custom column count override for grid matrix layout.
            fps: Playback frame rate for the atlas.

        Returns:
            SpriteAtlas domain object containing packed image, updated frame bboxes, and metadata.

        Raises:
            AtlasPackError: If frames sequence is empty, padding is invalid, or layout is unknown.
        """
        if not frames:
            raise AtlasPackError("Cannot pack empty frames sequence into atlas")
        if padding < 0:
            raise AtlasPackError(f"Atlas padding must be non-negative, got {padding}")

        # Resolve layout enum
        resolved_layout = self._resolve_layout(layout)

        # Normalize frames into Frame objects with standardized sizing
        normalized_frames = self._normalize_frames(frames, frame_size=frame_size, fps=fps)
        total_frames = len(normalized_frames)

        # Standardize heterogeneous frame dimensions if frame_size was not explicitly specified
        sizes = [f.size for f in normalized_frames]
        if len(set(sizes)) > 1:
            max_w = max(s[0] for s in sizes)
            max_h = max(s[1] for s in sizes)
            standardized: List[Frame] = []
            for f in normalized_frames:
                if f.size != (max_w, max_h):
                    pad_x = (max_w - f.width) // 2
                    pad_y = max_h - f.height  # bottom-align for character sprites
                    padded_img = np.zeros((max_h, max_w, 4), dtype=np.uint8)
                    padded_img[pad_y : pad_y + f.height, pad_x : pad_x + f.width] = f.to_numpy()
                    standardized.append(
                        Frame(
                            index=f.index,
                            image=padded_img,
                            duration_ms=f.duration_ms,
                            anchor_offset=f.anchor_offset,
                            timestamp=f.timestamp,
                        )
                    )
                else:
                    standardized.append(f)
            normalized_frames = standardized

        # Determine uniform frame dimensions
        frame_w = normalized_frames[0].width
        frame_h = normalized_frames[0].height

        # Calculate grid / strip dimensions and bounding boxes
        content_w, content_h, frame_bboxes = self._calculate_layout_geometry(
            layout=resolved_layout,
            frame_count=total_frames,
            frame_w=frame_w,
            frame_h=frame_h,
            padding=padding,
            columns=columns,
        )

        # Apply Power-of-Two canvas expansion if requested
        if power_of_two:
            canvas_w = next_power_of_two(content_w)
            canvas_h = next_power_of_two(content_h)
            if square_pot:
                square_dim = next_power_of_two(max(canvas_w, canvas_h))
                canvas_w = square_dim
                canvas_h = square_dim
        else:
            canvas_w = content_w
            canvas_h = content_h

        # Build composite RGBA canvas
        canvas_arr = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)

        updated_frames: List[Frame] = []
        for i, (orig_frame, bbox) in enumerate(zip(normalized_frames, frame_bboxes)):
            bx, by, bw, bh = bbox
            f_img = orig_frame.to_numpy()

            if resolved_layout != AtlasLayout.INDIVIDUAL_FRAMES:
                canvas_arr[by : by + bh, bx : bx + bw] = f_img
            else:
                # For individual frames, frame 0 is represented on canvas
                if i == 0:
                    canvas_arr[0:bh, 0:bw] = f_img

            # Clone frame with updated bounding box
            updated_frame = Frame(
                index=orig_frame.index,
                image=orig_frame.image,
                bbox=bbox,
                anchor_offset=orig_frame.anchor_offset,
                timestamp=orig_frame.timestamp,
                duration_ms=orig_frame.duration_ms,
            )
            updated_frames.append(updated_frame)

        atlas_obj = SpriteAtlas(
            image=canvas_arr,
            frames=updated_frames,
            layout=resolved_layout,
            fps=fps,
            size=(canvas_w, canvas_h),
        )

        if manifest_format is not None:
            atlas_obj.manifest = self._manifest_generator.generate(
                atlas=atlas_obj,
                format=manifest_format,
                image_name=image_name,
                action=action,
                **manifest_kwargs,
            )

        return atlas_obj

    def save(
        self,
        atlas: SpriteAtlas,
        output_path: Union[str, Path],
        compress_level: int = 6,
    ) -> Path:
        """Save a SpriteAtlas image as a lossless 32-bit RGBA PNG.

        Args:
            atlas: SpriteAtlas to save.
            output_path: Target PNG file path.
            compress_level: PNG zlib compression level (0-9, default 6).

        Returns:
            Path to the saved PNG file.

        Raises:
            AtlasPackError: If saving the atlas image fails.
        """
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            pil_img = atlas.to_pil()
            pil_img.save(out_path, format="PNG", compress_level=compress_level)
        except Exception as e:
            raise AtlasPackError(f"Failed to save sprite sheet atlas to {out_path}: {e}") from e

        return out_path

    def export_individual_frames(
        self,
        frames: Sequence[Union[Frame, Image.Image, np.ndarray]],
        output_dir: Union[str, Path],
        prefix: str = "frame_",
        extension: str = "png",
    ) -> List[Path]:
        """Export individual animation frames as separate zero-padded image files.

        Args:
            frames: Sequence of frames to export.
            output_dir: Target destination directory.
            prefix: Filename prefix (e.g. 'frame_').
            extension: Image file extension (e.g. 'png').

        Returns:
            List of Path objects for all saved frame files.

        Raises:
            AtlasPackError: If exporting frames fails.
        """
        if not frames:
            raise AtlasPackError("Cannot export empty frames list")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: List[Path] = []
        for i, frame in enumerate(frames):
            if isinstance(frame, Frame):
                pil_img = frame.to_pil()
            elif isinstance(frame, Image.Image):
                pil_img = frame.convert("RGBA") if frame.mode != "RGBA" else frame
            elif isinstance(frame, np.ndarray):
                pil_img = Image.fromarray(frame, mode="RGBA")
            else:
                raise AtlasPackError(f"Unsupported frame item type: {type(frame)}")

            frame_filename = f"{prefix}{i:03d}.{extension}"
            frame_path = out_dir / frame_filename
            try:
                pil_img.save(frame_path, format="PNG")
                saved_paths.append(frame_path)
            except Exception as e:
                raise AtlasPackError(f"Failed to save frame {i} to {frame_path}: {e}") from e

        return saved_paths

    def create_preview_gif(
        self,
        frames: Sequence[Union[Frame, Image.Image, np.ndarray]],
        output_path: Union[str, Path],
        fps: int = 12,
        loop: int = 0,
    ) -> Path:
        """Convenience method to export an animated preview GIF."""
        return self._preview_generator.create_gif(
            frames=frames, output_path=output_path, fps=fps, loop=loop
        )

    def create_preview_webp(
        self,
        frames: Sequence[Union[Frame, Image.Image, np.ndarray]],
        output_path: Union[str, Path],
        fps: int = 12,
        loop: int = 0,
    ) -> Path:
        """Convenience method to export an animated preview WebP."""
        return self._preview_generator.create_webp(
            frames=frames, output_path=output_path, fps=fps, loop=loop
        )

    def export_manifest(
        self,
        atlas: SpriteAtlas,
        output_path: Union[str, Path],
        format: Union[ManifestFormat, str] = ManifestFormat.GENERIC_JSON,
        image_name: Optional[str] = None,
        action: Optional[Union[ActionType, str]] = None,
        **kwargs: Any,
    ) -> Path:
        """Export game engine sprite sheet manifest JSON using ManifestGenerator.

        Args:
            atlas: SpriteAtlas to export manifest for.
            output_path: Target destination path for .json manifest.
            format: Target game engine format.
            image_name: Optional sprite sheet PNG filename.
            action: Optional action type or name.
            **kwargs: Extra arguments forwarded to the generator.

        Returns:
            Path to the saved JSON file.
        """
        return self._manifest_generator.save(
            atlas=atlas,
            output_path=output_path,
            format=format,
            image_name=image_name,
            action=action,
            **kwargs,
        )

    # -----------------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------------

    def _resolve_layout(self, layout: Union[AtlasLayout, str]) -> AtlasLayout:
        """Resolve string or enum to an AtlasLayout enum value."""
        if isinstance(layout, AtlasLayout):
            return layout
        try:
            return AtlasLayout.from_str(layout)
        except Exception as e:
            raise AtlasPackError(f"Invalid atlas layout '{layout}': {e}") from e

    def _normalize_frames(
        self,
        frames: Sequence[Union[Frame, Image.Image, np.ndarray]],
        frame_size: Optional[Tuple[int, int]] = None,
        fps: int = 12,
    ) -> List[Frame]:
        """Convert input frame sequence to uniform Frame instances."""
        normalized: List[Frame] = []
        duration_ms = 1000.0 / fps if fps > 0 else 83.33

        for i, item in enumerate(frames):
            if isinstance(item, Frame):
                frame_obj = item
            elif isinstance(item, Image.Image):
                frame_obj = Frame(index=i, image=item, duration_ms=duration_ms)
            elif isinstance(item, np.ndarray):
                frame_obj = Frame(index=i, image=item, duration_ms=duration_ms)
            else:
                raise AtlasPackError(f"Unsupported frame item at index {i}: {type(item)}")

            # Handle explicit frame_size targeting
            if frame_size is not None:
                target_w, target_h = frame_size
                if target_w <= 0 or target_h <= 0:
                    raise AtlasPackError(f"Invalid frame_size: {frame_size}")
                if frame_obj.size != frame_size:
                    pil_img = frame_obj.to_pil().resize(
                        (target_w, target_h), Image.Resampling.LANCZOS
                    )
                    frame_obj = Frame(
                        index=frame_obj.index,
                        image=np.array(pil_img),
                        duration_ms=frame_obj.duration_ms,
                        anchor_offset=frame_obj.anchor_offset,
                        timestamp=frame_obj.timestamp,
                    )

            normalized.append(frame_obj)

        return normalized

    def _calculate_layout_geometry(
        self,
        layout: AtlasLayout,
        frame_count: int,
        frame_w: int,
        frame_h: int,
        padding: int,
        columns: Optional[int] = None,
    ) -> Tuple[int, int, List[Tuple[int, int, int, int]]]:
        """Compute canvas (width, height) and (x, y, w, h) bounding box for each frame."""
        bboxes: List[Tuple[int, int, int, int]] = []

        if layout == AtlasLayout.HORIZONTAL_STRIP:
            total_w = frame_count * frame_w + max(0, frame_count - 1) * padding
            total_h = frame_h
            for i in range(frame_count):
                x = i * (frame_w + padding)
                y = 0
                bboxes.append((x, y, frame_w, frame_h))

        elif layout == AtlasLayout.VERTICAL_STRIP:
            total_w = frame_w
            total_h = frame_count * frame_h + max(0, frame_count - 1) * padding
            for i in range(frame_count):
                x = 0
                y = i * (frame_h + padding)
                bboxes.append((x, y, frame_w, frame_h))

        elif layout == AtlasLayout.GRID_MATRIX:
            if columns is not None and columns > 0:
                cols = columns
            else:
                cols = math.ceil(math.sqrt(frame_count))
            rows = math.ceil(frame_count / cols)

            total_w = cols * frame_w + max(0, cols - 1) * padding
            total_h = rows * frame_h + max(0, rows - 1) * padding

            for i in range(frame_count):
                c = i % cols
                r = i // cols
                x = c * (frame_w + padding)
                y = r * (frame_h + padding)
                bboxes.append((x, y, frame_w, frame_h))

        elif layout == AtlasLayout.INDIVIDUAL_FRAMES:
            total_w = frame_w
            total_h = frame_h
            for i in range(frame_count):
                bboxes.append((0, 0, frame_w, frame_h))

        else:
            raise AtlasPackError(f"Unsupported atlas layout: {layout}")

        return total_w, total_h, bboxes

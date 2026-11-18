"""PyReBack Bridge: Background removal, anti-edge refinement, and canvas compositing.

Integrates PyActionSprite with the local py_remove_background package for:
1. Input background isolation (remove_input_background).
2. Deformed frame edge refinement and anti-edge despill (refine_frame_edges).
3. Standardized transparent canvas composition (compose_on_canvas).
"""

from pathlib import Path
from typing import Any, Optional, Tuple, Union
import numpy as np
from PIL import Image

from py_action_sprite.domain.exceptions import PyReBackBridgeError
from py_action_sprite.domain.models import Frame
from py_remove_background import (
    AlignmentMode,
    BackgroundRemovalPipeline,
    CanvasCompositor,
    EdgeRefineConfig,
    EdgeRefiner,
    ProcessConfig,
    PyRemoveBackgroundError,
    remove_background,
)


class PyReBackBridge:
    """Wrapper and integration bridge around the py_remove_background engine."""

    def __init__(
        self,
        pipeline: Optional[BackgroundRemovalPipeline] = None,
        edge_refiner: Optional[EdgeRefiner] = None,
        compositor: Optional[CanvasCompositor] = None,
        use_mock: bool = False,
        model_name: Optional[str] = None,
    ):
        """Initialize the PyReBack bridge with optional component injection.

        Args:
            pipeline: Custom BackgroundRemovalPipeline instance.
            edge_refiner: Custom EdgeRefiner instance for edge matting and despill.
            compositor: Custom CanvasCompositor for layout and bounding box detection.
            use_mock: If True, configures pipeline to use MockSegmenter (fast, deterministic).
            model_name: Neural segmentation model name if pipeline is auto-created.
        """
        self.use_mock = use_mock
        self.model_name = model_name

        if pipeline is not None:
            self._pipeline = pipeline
        else:
            self._pipeline = BackgroundRemovalPipeline(
                use_mock=use_mock,
                model_name=model_name,
            )

        self._edge_refiner = edge_refiner if edge_refiner is not None else EdgeRefiner()
        self._compositor = compositor if compositor is not None else CanvasCompositor()

    @property
    def pipeline(self) -> BackgroundRemovalPipeline:
        """Active background removal pipeline."""
        return self._pipeline

    @property
    def edge_refiner(self) -> EdgeRefiner:
        """Active edge refiner engine."""
        return self._edge_refiner

    @property
    def compositor(self) -> CanvasCompositor:
        """Active canvas compositor."""
        return self._compositor

    def remove_input_background(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        config: Optional[ProcessConfig] = None,
        **kwargs: Any,
    ) -> Image.Image:
        """Remove background from character image using PyReBack pipeline.

        Args:
            image: Source image as file path, PIL Image, or numpy array.
            config: Optional ProcessConfig override.
            **kwargs: Extra parameters to override on ProcessConfig (e.g. target_size).

        Returns:
            Clean 32-bit RGBA PIL Image with isolated foreground.

        Raises:
            PyReBackBridgeError: If background removal fails.
        """
        try:
            # Default to enabling 3-tier anti-edge refiner if config not provided
            if config is None and "anti_edge" not in kwargs:
                kwargs["anti_edge"] = True

            result = self.pipeline.process(image, config=config, **kwargs)
            if not isinstance(result, Image.Image):
                result = Image.fromarray(result, mode="RGBA")
            elif result.mode != "RGBA":
                result = result.convert("RGBA")
            return result
        except PyRemoveBackgroundError as exc:
            raise PyReBackBridgeError(f"Background removal failed: {exc}") from exc
        except Exception as exc:
            raise PyReBackBridgeError(f"Failed to process image through PyReBack: {exc}") from exc

    def refine_frame_edges(
        self,
        image: Union[Image.Image, np.ndarray, Frame],
        smooth_radius: float = 2.0,
        trim_pixels: int = 1,
        decontaminate: bool = True,
        config: Optional[EdgeRefineConfig] = None,
    ) -> Union[Image.Image, np.ndarray, Frame]:
        """Apply 3-tier anti-edge refinement to eliminate interpolation halos and fringe.

        Applies:
        1. Guided filter alpha smoothing (feather_radius).
        2. Morphological border trim (erode_size).
        3. Euclidean distance transform color despill (color_decontaminate).

        Args:
            image: RGBA PIL Image, 4-channel numpy array, or Frame domain model.
            smooth_radius: Alpha feathering / smoothing radius.
            trim_pixels: Morphological border erosion size in pixels.
            decontaminate: Whether to run Euclidean color despill.
            config: Optional EdgeRefineConfig override.

        Returns:
            Refined image in matching type (PIL Image, np.ndarray, or Frame).

        Raises:
            PyReBackBridgeError: If edge refinement fails.
        """
        cfg = config or EdgeRefineConfig(
            enabled=True,
            feather_radius=smooth_radius,
            erode_size=trim_pixels,
            color_decontaminate=decontaminate,
        )

        try:
            if isinstance(image, Frame):
                frame_img = image.image
                if isinstance(frame_img, np.ndarray):
                    refined_arr = self.edge_refiner.refine(frame_img, config=cfg)
                    return Frame(
                        index=image.index,
                        image=refined_arr,
                        bbox=image.bbox,
                        anchor_offset=image.anchor_offset,
                        timestamp=image.timestamp,
                        duration_ms=image.duration_ms,
                    )
                else:
                    pil_img = frame_img if frame_img.mode == "RGBA" else frame_img.convert("RGBA")
                    refined_pil = self.edge_refiner.refine(pil_img, config=cfg)
                    return Frame(
                        index=image.index,
                        image=refined_pil,
                        bbox=image.bbox,
                        anchor_offset=image.anchor_offset,
                        timestamp=image.timestamp,
                        duration_ms=image.duration_ms,
                    )

            if isinstance(image, Image.Image):
                pil_img = image if image.mode == "RGBA" else image.convert("RGBA")
                refined = self.edge_refiner.refine(pil_img, config=cfg)
                if not isinstance(refined, Image.Image):
                    refined = Image.fromarray(refined, mode="RGBA")
                return refined

            if isinstance(image, np.ndarray):
                if image.ndim != 3 or image.shape[2] != 4:
                    raise PyReBackBridgeError(
                        f"Expected 4-channel RGBA numpy array, got shape {image.shape}"
                    )
                refined = self.edge_refiner.refine(image, config=cfg)
                if isinstance(refined, Image.Image):
                    refined = np.array(refined)
                return refined

            raise PyReBackBridgeError(
                f"Unsupported image type for refine_frame_edges: {type(image).__name__}. "
                "Expected PIL.Image, numpy.ndarray, or Frame."
            )
        except PyReBackBridgeError:
            raise
        except Exception as exc:
            raise PyReBackBridgeError(f"Edge refinement failed: {exc}") from exc

    def compose_on_canvas(
        self,
        image: Union[Image.Image, np.ndarray, Frame],
        target_size: Tuple[int, int] = (400, 600),
        alignment: Union[AlignmentMode, str] = AlignmentMode.BOTTOM,
        margin: int = 10,
        **kwargs: Any,
    ) -> Union[Image.Image, Frame]:
        """Scale and place image on canvas using PyReBack compositor.

        Args:
            image: Source PIL Image, numpy array, or Frame.
            target_size: Output canvas dimensions (width, height).
            alignment: Placement alignment (BOTTOM, CENTER, TOP).
            margin: Margin in pixels from aligned border.
            **kwargs: Extra parameters for compositor.

        Returns:
            Placed image or updated Frame on transparent canvas.
        """
        try:
            is_frame = isinstance(image, Frame)
            if is_frame:
                pil_img = image.to_pil()
            elif isinstance(image, np.ndarray):
                pil_img = Image.fromarray(image, mode="RGBA")
            elif isinstance(image, Image.Image):
                pil_img = image if image.mode == "RGBA" else image.convert("RGBA")
            else:
                raise PyReBackBridgeError(f"Unsupported image type: {type(image).__name__}")

            composed = self.compositor.process(
                pil_img,
                target_size=target_size,
                alignment=alignment,
                margin=margin,
                **kwargs,
            )

            if is_frame:
                return Frame(
                    index=image.index,
                    image=composed,
                    bbox=(0, 0, target_size[0], target_size[1]),
                    anchor_offset=image.anchor_offset,
                    timestamp=image.timestamp,
                    duration_ms=image.duration_ms,
                )
            return composed
        except Exception as exc:
            raise PyReBackBridgeError(f"Canvas composition failed: {exc}") from exc

    def detect_bounding_box(
        self,
        image: Union[Image.Image, np.ndarray, Frame],
        threshold: int = 5,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Detect tight bounding box [x_min, y_min, x_max, y_max] from alpha channel."""
        try:
            if isinstance(image, Frame):
                source = image.image
            else:
                source = image
            bbox = self.compositor.detect_bounding_box(source, threshold=threshold)
            if bbox is None:
                return None
            return (bbox.x_min, bbox.y_min, bbox.x_max, bbox.y_max)
        except Exception as exc:
            raise PyReBackBridgeError(f"Bounding box detection failed: {exc}") from exc


def remove_input_background(
    image: Union[str, Path, Image.Image, np.ndarray],
    config: Optional[ProcessConfig] = None,
    use_mock: bool = False,
    **kwargs: Any,
) -> Image.Image:
    """Convenience functional wrapper for PyReBackBridge.remove_input_background."""
    bridge = PyReBackBridge(use_mock=use_mock)
    return bridge.remove_input_background(image, config=config, **kwargs)


def refine_frame_edges(
    image: Union[Image.Image, np.ndarray, Frame],
    smooth_radius: float = 2.0,
    trim_pixels: int = 1,
    decontaminate: bool = True,
    config: Optional[EdgeRefineConfig] = None,
) -> Union[Image.Image, np.ndarray, Frame]:
    """Convenience functional wrapper for PyReBackBridge.refine_frame_edges."""
    bridge = PyReBackBridge()
    return bridge.refine_frame_edges(
        image,
        smooth_radius=smooth_radius,
        trim_pixels=trim_pixels,
        decontaminate=decontaminate,
        config=config,
    )

"""ActionSpritePipeline: End-to-End Orchestrator Service (Phase 8).

Orchestrates the entire character animation and sprite generation lifecycle:
1. Input Pre-clean: Background isolation & validation via PyReBack.
2. Rigging: Contour extraction, 10-keypoint joint estimation, and Delaunay triangulation.
3. Kinematics & Warping: Forward kinematics, continuous phase sampling, and mesh deformation.
4. Ground Anchoring: Dynamic ground-contact foot stabilization (Feature 6.1).
5. Edge Refinement: 3-tier sub-pixel anti-edge despill and matting.
6. Atlas Packing: Multi-layout sprite sheet packing (Strip, Grid, Vertical) (Feature 6.3).
7. Manifest Generation: Game engine metadata JSON export (Godot 4, Unity, Phaser, Generic) (Feature 6.4).
8. Animated Preview: Lossless transparent GIF export.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from py_action_sprite.core.engines.base import IAnimationEngine
from py_action_sprite.core.engines.factory import EngineFactory
from py_action_sprite.core.engines.procedural import ProceduralMeshEngine
from py_action_sprite.core.packer.atlas_packer import AtlasPacker, ISpritePacker
from py_action_sprite.core.packer.manifest import ManifestGenerator
from py_action_sprite.core.postprocess.ground_anchor import GroundAnchor
from py_action_sprite.core.postprocess.pyreback_bridge import PyReBackBridge
from py_action_sprite.core.rigging import build_rig
from py_action_sprite.domain.enums import ActionType, AnchorMode, AtlasLayout, ManifestFormat
from py_action_sprite.domain.exceptions import ConfigurationError, KinematicError
from py_action_sprite.domain.models import (
    Frame,
    PipelineConfig,
    PipelineResult,
    RigModel,
    SpriteAtlas,
    SquashStretchConfig,
)


class ActionSpritePipeline:
    """High-level application service orchestrating end-to-end 2D sprite generation."""

    def __init__(
        self,
        engine: Optional[IAnimationEngine] = None,
        pyreback_bridge: Optional[PyReBackBridge] = None,
        ground_anchor: Optional[GroundAnchor] = None,
        atlas_packer: Optional[ISpritePacker] = None,
        manifest_generator: Optional[ManifestGenerator] = None,
    ) -> None:
        """Initialize pipeline with pluggable components (Dependency Injection).

        Args:
            engine: Animation generation engine (defaults to ProceduralMeshEngine).
            pyreback_bridge: PyReBack integration bridge for matting and edge refinement.
            ground_anchor: Ground baseline stabilization engine (Feature 6.1).
            atlas_packer: Multi-layout sprite sheet packer (Feature 6.3).
            manifest_generator: Engine metadata manifest exporter (Feature 6.4).
        """
        self.engine = engine if engine is not None else ProceduralMeshEngine()
        self.pyreback_bridge = pyreback_bridge if pyreback_bridge is not None else PyReBackBridge()
        self.ground_anchor = ground_anchor if ground_anchor is not None else GroundAnchor()
        self.atlas_packer = atlas_packer if atlas_packer is not None else AtlasPacker()
        self.manifest_generator = manifest_generator if manifest_generator is not None else ManifestGenerator()

    # -----------------------------------------------------------------------
    # Main Execution Entry Points
    # -----------------------------------------------------------------------

    def generate(
        self,
        input_image: Union[str, Path, Image.Image, np.ndarray],
        action: Optional[Union[ActionType, str]] = None,
        number_of_frames: Optional[int] = None,
        config: Optional[PipelineConfig] = None,
        output_path: Optional[Union[str, Path]] = None,
        layout: Optional[Union[AtlasLayout, str]] = None,
        manifest_format: Optional[Union[ManifestFormat, str]] = None,
        fps: Optional[int] = None,
        frame_size: Optional[Tuple[int, int]] = None,
        ground_alignment: Optional[bool] = None,
        anchor_mode: Optional[Union[AnchorMode, str]] = None,
        squash_stretch: Optional[bool] = None,
        squash_stretch_config: Optional[SquashStretchConfig] = None,
        margin: Optional[int] = None,
        engine: Optional[str] = None,
        export_frames: Optional[bool] = None,
        export_gif: Optional[bool] = None,
        export_json: Optional[bool] = None,
        refine_edges: Optional[bool] = None,
        clean_input: Optional[bool] = None,
        rig: Optional[RigModel] = None,
        **kwargs: Any,
    ) -> PipelineResult:
        """Generate an engine-ready animated sprite sheet from a character image.

        Args:
            input_image: Source image as file path, PIL Image, or numpy array.
            action: Animation action to generate (e.g. ActionType.RUN, 'run', 'jump').
            number_of_frames: Total number of animation frames (N >= 2).
            config: Optional global PipelineConfig object.
            output_path: Destination path for the sprite sheet PNG or frames directory.
            layout: Atlas layout ('horizontal_strip', 'grid', 'vertical_strip', 'individual_frames').
            manifest_format: Target game engine JSON manifest ('godot', 'unity', 'phaser', 'generic').
            fps: Playback frame rate for the animation.
            frame_size: Optional uniform dimensions (w, h) for each frame canvas.
            ground_alignment: Whether to stabilize ground-contact baseline (Feature 6.1).
            anchor_mode: Ground anchor mode (GROUND_BASELINE, CENTER_PIVOT, etc.).
            squash_stretch: Whether to apply volume-preserving squash/stretch (Feature 6.2).
            squash_stretch_config: Custom squash/stretch configuration parameters.
            margin: Ground baseline margin in pixels.
            engine: Engine backend ('procedural' or 'neural_tps').
            export_frames: Whether to export individual frame PNGs alongside the atlas.
            export_gif: Whether to generate an animated preview GIF.
            export_json: Whether to generate an engine manifest JSON file.
            refine_edges: Whether to run 3-tier sub-pixel anti-edge refinement.
            clean_input: Explicit override for pre-cleaning input image with PyReBack.
            rig: Optional pre-built character RigModel.
            **kwargs: Extra parameters forwarded to underlying components.

        Returns:
            PipelineResult containing generated file paths, SpriteAtlas, and Frames.
        """
        # 1. Resolve effective configuration
        effective_config = self._resolve_config(
            config=config,
            action=action,
            number_of_frames=number_of_frames,
            output_path=output_path,
            layout=layout,
            manifest_format=manifest_format,
            fps=fps,
            frame_size=frame_size,
            ground_alignment=ground_alignment,
            anchor_mode=anchor_mode,
            squash_stretch=squash_stretch,
            squash_stretch_config=squash_stretch_config,
            margin=margin,
            engine=engine,
            export_frames=export_frames,
            export_gif=export_gif,
            export_json=export_json,
            refine_edges=refine_edges,
            clean_input=clean_input,
            **kwargs,
        )

        # 2. Resolve input image & clean background if needed
        raw_image, character_stem = self._resolve_input_image(input_image)
        clean_character = self._clean_character(raw_image, clean_input=effective_config.clean_input)

        # 3. Rigging & Skeletal Mesh Construction
        character_rig = rig if rig is not None else build_rig(clean_character)

        # 4. Resolve generation engine backend
        if isinstance(engine, IAnimationEngine):
            active_engine = engine
        elif engine is not None and self.engine is not None and self.engine.name == str(engine).lower():
            active_engine = self.engine
        elif engine is not None:
            engine_kwargs = {"config": effective_config.comfyui_config} if str(engine).lower() == "comfyui" else {}
            active_engine = EngineFactory.create_engine(engine, **engine_kwargs)
        elif config is not None and config.engine and config.engine != self.engine.name:
            engine_kwargs = {"config": effective_config.comfyui_config} if config.engine == "comfyui" else {}
            active_engine = EngineFactory.create_engine(config.engine, **engine_kwargs)
        elif effective_config.engine and effective_config.engine != self.engine.name:
            engine_kwargs = {"config": effective_config.comfyui_config} if effective_config.engine == "comfyui" else {}
            active_engine = EngineFactory.create_engine(effective_config.engine, **engine_kwargs)
        else:
            active_engine = self.engine

        # 5. Kinematic Frame Generation & Mesh Warping
        raw_frames = active_engine.render_animation(
            image=clean_character,
            action=effective_config.action,
            number_of_frames=effective_config.number_of_frames,
            rig=character_rig,
            canvas_size=effective_config.frame_size,
            fps=effective_config.fps,
            squash_stretch=effective_config.squash_stretch,
            squash_config=effective_config.squash_stretch_config,
        )

        # 5. Ground-Contact Baseline Anchoring (Feature 6.1)
        if effective_config.ground_alignment:
            stabilization_results = self.ground_anchor.stabilize_sequence(
                frames=raw_frames,
                target_size=effective_config.frame_size,
                action=effective_config.action,
                margin=effective_config.margin,
                anchor_mode=effective_config.anchor_mode,
            )
            anchored_frames = [
                res.frame for res in stabilization_results if res.frame is not None
            ]
        else:
            anchored_frames = raw_frames

        # 6. PyReBack Edge Refinement
        if effective_config.refine_edges:
            refined_frames: List[Frame] = []
            for f in anchored_frames:
                ref_res = self.pyreback_bridge.refine_frame_edges(f)
                if isinstance(ref_res, Frame):
                    refined_frames.append(ref_res)
                else:
                    refined_frames.append(
                        Frame(
                            index=f.index,
                            image=ref_res,
                            bbox=f.bbox,
                            anchor_offset=f.anchor_offset,
                            timestamp=f.timestamp,
                            duration_ms=f.duration_ms,
                        )
                    )
            final_frames = refined_frames
        else:
            final_frames = anchored_frames

        # 7. Packing, Manifest Generation, and File Saving
        return self._export_assets(
            frames=final_frames,
            config=effective_config,
            character_stem=character_stem,
        )

    def run(
        self,
        input_image: Union[str, Path, Image.Image, np.ndarray],
        **kwargs: Any,
    ) -> PipelineResult:
        """Convenience alias for generate."""
        return self.generate(input_image=input_image, **kwargs)

    def __call__(
        self,
        input_image: Union[str, Path, Image.Image, np.ndarray],
        **kwargs: Any,
    ) -> PipelineResult:
        """Enable callable syntax: result = pipeline(image, action="run")."""
        return self.generate(input_image=input_image, **kwargs)

    # -----------------------------------------------------------------------
    # Internal Pipeline Steps & Helpers
    # -----------------------------------------------------------------------

    def _resolve_input_image(
        self,
        input_image: Union[str, Path, Image.Image, np.ndarray],
    ) -> Tuple[Image.Image, str]:
        """Validate input image existence and load into RGBA PIL Image."""
        if isinstance(input_image, (str, Path)):
            path = Path(input_image)
            if not path.exists():
                raise FileNotFoundError(f"Input character image not found: {path}")
            stem = path.stem
            try:
                with Image.open(path) as img:
                    rgba_img = img.convert("RGBA")
                return rgba_img, stem
            except Exception as e:
                raise ConfigurationError(f"Failed to open image file {path}: {e}") from e

        if isinstance(input_image, Image.Image):
            rgba_img = (
                input_image.convert("RGBA")
                if input_image.mode != "RGBA"
                else input_image.copy()
            )
            return rgba_img, "character"

        if isinstance(input_image, np.ndarray):
            try:
                if input_image.ndim == 2:
                    rgba_img = Image.fromarray(input_image).convert("RGBA")
                elif input_image.ndim == 3:
                    if input_image.shape[2] == 4:
                        rgba_img = Image.fromarray(input_image, mode="RGBA")
                    elif input_image.shape[2] == 3:
                        rgba_img = Image.fromarray(input_image, mode="RGB").convert("RGBA")
                    else:
                        raise ConfigurationError(
                            f"Unsupported numpy array channel count: {input_image.shape}"
                        )
                else:
                    raise ConfigurationError(
                        f"Unsupported numpy array dimensions: {input_image.ndim}"
                    )
                return rgba_img, "character"
            except Exception as e:
                raise ConfigurationError(f"Failed to parse numpy image: {e}") from e

        raise ConfigurationError(
            f"Unsupported input_image type: {type(input_image).__name__}. "
            "Expected str, Path, PIL.Image.Image, or numpy.ndarray."
        )

    def _clean_character(
        self,
        image: Image.Image,
        clean_input: Optional[bool] = None,
    ) -> Image.Image:
        """Isolate foreground if background removal is requested or needed."""
        if clean_input is True:
            return self.pyreback_bridge.remove_input_background(image)

        if clean_input is False:
            return image

        # Automatic detection: check if image already has transparent cutout
        alpha = np.array(image.split()[-1])
        has_transparency = np.any(alpha < 250)
        has_foreground = np.any(alpha > 10)

        if has_transparency and has_foreground:
            # Character is already an isolated RGBA cutout
            return image

        # Opaque image: isolate character foreground using PyReBack
        return self.pyreback_bridge.remove_input_background(image)

    def _resolve_config(
        self,
        config: Optional[PipelineConfig] = None,
        **overrides: Any,
    ) -> PipelineConfig:
        """Merge base PipelineConfig with explicitly supplied keyword overrides."""
        clean_overrides = {k: v for k, v in overrides.items() if v is not None}
        comfyui_server = clean_overrides.pop("comfyui_server", None)

        if "engine" in clean_overrides and isinstance(clean_overrides["engine"], IAnimationEngine):
            clean_overrides["engine"] = clean_overrides["engine"].name

        if config is not None:
            config_dict = config.model_dump()
            config_dict.update(clean_overrides)
            res_config = PipelineConfig(**config_dict)
        else:
            res_config = PipelineConfig(**clean_overrides)

        if comfyui_server:
            res_config.comfyui_config.server_address = str(comfyui_server)

        return res_config

    def _export_assets(
        self,
        frames: List[Frame],
        config: PipelineConfig,
        character_stem: str,
    ) -> PipelineResult:
        """Pack atlas, export metadata manifest, animated preview, and frames."""
        action_name = config.action.value
        is_individual_frames_layout = config.layout == AtlasLayout.INDIVIDUAL_FRAMES

        # Determine target file and directory paths
        if config.output_path is not None:
            p = Path(config.output_path)
            if p.suffix.lower() == ".png":
                atlas_path = p
                out_dir = p.parent
            else:
                out_dir = p
                atlas_path = out_dir / f"{character_stem}_{action_name}_atlas.png"
        else:
            out_dir = Path("output")
            atlas_path = out_dir / f"{character_stem}_{action_name}_atlas.png"

        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Handle INDIVIDUAL_FRAMES layout mode
        if is_individual_frames_layout:
            frames_dir = out_dir if config.output_path is not None and Path(config.output_path).suffix == "" else out_dir / f"{atlas_path.stem}_frames"
            frame_paths = self.atlas_packer.export_individual_frames(frames, output_dir=frames_dir)

            atlas = self.atlas_packer.pack(
                frames=frames,
                layout=config.layout,
                frame_size=config.frame_size,
                fps=config.fps,
                manifest_format=config.manifest_format,
                image_name=atlas_path.name,
                action=config.action,
            )

            manifest_path: Optional[Path] = None
            if config.export_json:
                manifest_path = frames_dir / f"{character_stem}_{action_name}.json"
                self.manifest_generator.save(
                    atlas=atlas,
                    output_path=manifest_path,
                    format=config.manifest_format,
                    image_name=atlas_path.name,
                    action=config.action,
                )

            gif_path: Optional[Path] = None
            if config.export_gif:
                gif_path = frames_dir / f"{character_stem}_{action_name}.gif"
                self.atlas_packer.create_preview_gif(frames, output_path=gif_path, fps=config.fps)

            return PipelineResult(
                atlas_path=None,
                manifest_path=manifest_path,
                gif_path=gif_path,
                frame_paths=frame_paths,
                atlas=atlas,
                frames=frames,
            )

        # 2. Standard Atlas Packing (Horizontal Strip, Grid Matrix, Vertical Strip)
        atlas = self.atlas_packer.pack(
            frames=frames,
            layout=config.layout,
            frame_size=config.frame_size,
            fps=config.fps,
            manifest_format=config.manifest_format,
            image_name=atlas_path.name,
            action=config.action,
        )

        self.atlas_packer.save(atlas, output_path=atlas_path)

        # 3. Export Game Engine Manifest JSON
        manifest_path = None
        if config.export_json:
            manifest_path = atlas_path.with_suffix(".json")
            self.manifest_generator.save(
                atlas=atlas,
                output_path=manifest_path,
                format=config.manifest_format,
                image_name=atlas_path.name,
                action=config.action,
            )

        # 4. Export Animated Preview GIF
        gif_path = None
        if config.export_gif:
            gif_path = atlas_path.with_suffix(".gif")
            self.atlas_packer.create_preview_gif(
                frames=frames,
                output_path=gif_path,
                fps=config.fps,
            )

        # 5. Export individual frames alongside atlas if requested
        frame_paths: List[Path] = []
        if config.export_frames:
            frames_dir = atlas_path.parent / f"{atlas_path.stem}_frames"
            frame_paths = self.atlas_packer.export_individual_frames(
                frames=frames,
                output_dir=frames_dir,
            )

        return PipelineResult(
            atlas_path=atlas_path,
            manifest_path=manifest_path,
            gif_path=gif_path,
            frame_paths=frame_paths,
            atlas=atlas,
            frames=frames,
        )

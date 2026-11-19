"""Domain entities, data structures, and configuration models for PyActionSprite."""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from py_action_sprite.domain.enums import (
    ActionType,
    AnchorMode,
    AtlasLayout,
    ManifestFormat,
)


class SquashStretchConfig(BaseModel):
    """Configuration for volume-preserving squash and stretch physics (Feature 6.2)."""

    enabled: bool = True
    amplitude: float = Field(default=0.15, ge=0.0)
    phase_offset: float = 0.0
    volume_preservation: bool = True
    max_stretch: float = Field(default=1.5, ge=1.0)
    min_squash: float = Field(default=0.5, gt=0.0)

    def compute_scale(self, sy: float) -> Tuple[float, float]:
        """Compute (sx, sy) scale factors obeying the volume preservation constraint sx * sy = 1."""
        if self.volume_preservation and sy > 0.0:
            sx = 1.0 / sy
        else:
            sx = 1.0
        return (sx, sy)

    def validate_volume(self, sx: float, sy: float, tolerance: float = 1e-3) -> bool:
        """Check whether the volume preservation constraint sx * sy ~= 1.0 holds within tolerance."""
        return abs(sx * sy - 1.0) <= tolerance


class Keypoint(BaseModel):
    """2D anatomical keypoint on a character silhouette."""

    name: str
    x: float
    y: float
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @property
    def coords(self) -> Tuple[float, float]:
        """Return (x, y) coordinates."""
        return (self.x, self.y)

    def distance_to(self, other: "Keypoint") -> float:
        """Calculate Euclidean distance to another keypoint."""
        return math.hypot(self.x - other.x, self.y - other.y)


class Bone(BaseModel):
    """Skeletal bone segment connecting a parent joint to a child joint."""

    name: str
    parent_joint: str
    child_joint: str
    length: float = Field(default=0.0, ge=0.0)
    rotation: float = 0.0
    weight: float = Field(default=1.0, ge=0.0)


class PoseTransform(BaseModel):
    """Kinematic pose at a specific action phase t in [0, 1]."""

    phase: float = Field(ge=0.0, le=1.0)
    joint_rotations: Dict[str, float] = Field(default_factory=dict)
    root_offset: Tuple[float, float] = (0.0, 0.0)
    scale: Tuple[float, float] = (1.0, 1.0)


class RigModel(BaseModel):
    """2D Character skeletal hierarchy and deformable mesh."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    keypoints: Dict[str, Keypoint]
    bones: List[Bone] = Field(default_factory=list)
    vertices: Optional[np.ndarray] = None
    triangles: Optional[np.ndarray] = None
    skinning_weights: Optional[np.ndarray] = None
    root_keypoint: str = "root"
    character_bbox: Optional[Tuple[int, int, int, int]] = None

    def get_keypoint(self, name: str) -> Optional[Keypoint]:
        """Retrieve keypoint by name."""
        return self.keypoints.get(name)

    def get_bone(self, name: str) -> Optional[Bone]:
        """Retrieve bone by name."""
        for bone in self.bones:
            if bone.name == name:
                return bone
        return None

    @property
    def has_mesh(self) -> bool:
        """Whether a triangular mesh has been generated for this rig."""
        return self.vertices is not None and self.triangles is not None

    @property
    def vertex_count(self) -> int:
        """Total vertices in mesh."""
        return len(self.vertices) if self.vertices is not None else 0

    @property
    def triangle_count(self) -> int:
        """Total triangles in mesh."""
        return len(self.triangles) if self.triangles is not None else 0


class Frame(BaseModel):
    """Single rendered animation frame."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: int = Field(ge=0)
    image: Union[np.ndarray, Image.Image]
    bbox: Optional[Tuple[int, int, int, int]] = None
    anchor_offset: Tuple[float, float] = (0.0, 0.0)
    timestamp: float = Field(default=0.0, ge=0.0)
    duration_ms: float = Field(default=83.33, gt=0.0)

    @property
    def width(self) -> int:
        """Frame width in pixels."""
        if isinstance(self.image, np.ndarray):
            return int(self.image.shape[1])
        return int(self.image.width)

    @property
    def height(self) -> int:
        """Frame height in pixels."""
        if isinstance(self.image, np.ndarray):
            return int(self.image.shape[0])
        return int(self.image.height)

    @property
    def size(self) -> Tuple[int, int]:
        """Frame dimensions (width, height)."""
        return (self.width, self.height)

    def to_pil(self) -> Image.Image:
        """Convert image to PIL RGBA Image."""
        if isinstance(self.image, Image.Image):
            return self.image if self.image.mode == "RGBA" else self.image.convert("RGBA")
        return Image.fromarray(self.image)

    def to_numpy(self) -> np.ndarray:
        """Convert image to uint8 RGBA numpy array."""
        if isinstance(self.image, np.ndarray):
            return self.image
        return np.array(self.image.convert("RGBA"))


class SpriteAtlas(BaseModel):
    """Engine-ready packed sprite sheet atlas."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    image: Union[np.ndarray, Image.Image]
    frames: List[Frame] = Field(default_factory=list)
    layout: AtlasLayout
    fps: int = Field(default=12, ge=1, le=60)
    size: Tuple[int, int]
    manifest: Optional[Dict[str, Any]] = None

    @property
    def total_frames(self) -> int:
        """Total number of frames in atlas."""
        return len(self.frames)

    @property
    def width(self) -> int:
        """Atlas image width."""
        return self.size[0]

    @property
    def height(self) -> int:
        """Atlas image height."""
        return self.size[1]

    def to_pil(self) -> Image.Image:
        """Convert atlas image to PIL RGBA Image."""
        if isinstance(self.image, Image.Image):
            return self.image if self.image.mode == "RGBA" else self.image.convert("RGBA")
        return Image.fromarray(self.image)

    def to_numpy(self) -> np.ndarray:
        """Convert atlas image to uint8 RGBA numpy array."""
        if isinstance(self.image, np.ndarray):
            return self.image
        return np.array(self.image.convert("RGBA"))


class ComfyUIConfig(BaseModel):
    """Configuration settings for ComfyUI API backend bridge (SD 1.5 + ControlNet + IP-Adapter)."""

    server_address: str = "127.0.0.1:8188"
    checkpoint_name: str = "v1-5-pruned-emaonly.safetensors"
    controlnet_name: str = "control_v11p_sd15_openpose.safetensors"
    ip_adapter_file: str = "ip-adapter_sd15.safetensors"
    clip_vision_file: str = "model.safetensors"
    ip_adapter_weight: float = Field(default=0.80, ge=0.0, le=2.0)
    controlnet_strength: float = Field(default=0.90, ge=0.0, le=2.0)
    steps: int = Field(default=20, ge=1, le=100)
    cfg_scale: float = Field(default=7.0, ge=1.0, le=30.0)
    sampler_name: str = "euler_ancestral"
    scheduler: str = "karras"
    denoise: float = Field(default=1.0, ge=0.0, le=1.0)
    positive_prompt_prefix: str = "masterpiece, best quality, 2d game sprite sheet, clean colors, solid green background"
    negative_prompt: str = "low quality, worst quality, realistic, complex background, blurry, deformed"
    target_cell_size: int = Field(default=192, ge=64, le=512)
    timeout_seconds: float = Field(default=300.0, ge=5.0)


class PipelineConfig(BaseModel):
    """Global configuration settings for PyActionSprite pipeline."""

    action: ActionType = ActionType.RUN
    number_of_frames: int = Field(default=8, ge=2, le=64)
    output_path: Optional[Union[Path, str]] = None
    layout: AtlasLayout = AtlasLayout.HORIZONTAL_STRIP
    manifest_format: ManifestFormat = ManifestFormat.GENERIC_JSON
    fps: int = Field(default=12, ge=1, le=60)
    frame_size: Optional[Tuple[int, int]] = None
    ground_alignment: bool = True
    anchor_mode: AnchorMode = AnchorMode.GROUND_BASELINE
    squash_stretch: bool = True
    squash_stretch_config: SquashStretchConfig = Field(default_factory=SquashStretchConfig)
    margin: int = Field(default=10, ge=0)
    engine: str = Field(default="procedural")
    comfyui_config: ComfyUIConfig = Field(default_factory=ComfyUIConfig)
    export_frames: bool = False
    export_gif: bool = True
    export_json: bool = True
    refine_edges: bool = False
    clean_input: Optional[bool] = None

    @field_validator("action", mode="before")
    @classmethod
    def _validate_action(cls, v: Any) -> ActionType:
        if isinstance(v, str):
            return ActionType.from_str(v)
        return v

    @field_validator("layout", mode="before")
    @classmethod
    def _validate_layout(cls, v: Any) -> AtlasLayout:
        if isinstance(v, str):
            return AtlasLayout.from_str(v)
        return v

    @field_validator("manifest_format", mode="before")
    @classmethod
    def _validate_manifest_format(cls, v: Any) -> ManifestFormat:
        if isinstance(v, str):
            return ManifestFormat.from_str(v)
        return v

    @field_validator("anchor_mode", mode="before")
    @classmethod
    def _validate_anchor_mode(cls, v: Any) -> AnchorMode:
        if isinstance(v, str):
            return AnchorMode.from_str(v)
        return v

    @field_validator("frame_size")
    @classmethod
    def _validate_frame_size(cls, v: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        if v is not None:
            if len(v) != 2 or v[0] <= 0 or v[1] <= 0:
                raise ValueError(f"frame_size must contain positive dimensions (w > 0, h > 0), got {v}")
        return v

    @field_validator("engine")
    @classmethod
    def _validate_engine(cls, v: str) -> str:
        valid_engines = {"procedural", "neural_tps", "animated_drawings", "comfyui"}
        val = str(v).lower().replace("-", "_")
        if val not in valid_engines:
            raise ValueError(f"engine must be one of {valid_engines}, got '{v}'")
        return val


class PipelineResult(BaseModel):
    """Result of an end-to-end ActionSpritePipeline execution."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    atlas_path: Optional[Path] = None
    manifest_path: Optional[Path] = None
    gif_path: Optional[Path] = None
    frame_paths: List[Path] = Field(default_factory=list)
    atlas: Optional[SpriteAtlas] = None
    frames: List[Frame] = Field(default_factory=list)

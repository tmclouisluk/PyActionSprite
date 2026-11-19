"""Domain layer for PyActionSprite containing enums, exceptions, and models."""

from py_action_sprite.domain.enums import (
    ActionType,
    AnchorMode,
    AtlasLayout,
    EngineType,
    JointType,
    ManifestFormat,
)
from py_action_sprite.domain.exceptions import (
    AtlasPackError,
    ConfigurationError,
    KinematicError,
    ManifestError,
    PyActionSpriteError,
    PyReBackBridgeError,
    RiggingError,
)
from py_action_sprite.domain.models import (
    Bone,
    Frame,
    Keypoint,
    PipelineConfig,
    PipelineResult,
    PoseTransform,
    RigModel,
    SpriteAtlas,
    SquashStretchConfig,
)

__all__ = [
    # Enums
    "ActionType",
    "AtlasLayout",
    "AnchorMode",
    "EngineType",
    "JointType",
    "ManifestFormat",
    # Exceptions
    "PyActionSpriteError",
    "RiggingError",
    "KinematicError",
    "AtlasPackError",
    "PyReBackBridgeError",
    "ConfigurationError",
    "ManifestError",
    # Models
    "SquashStretchConfig",
    "Keypoint",
    "Bone",
    "PoseTransform",
    "RigModel",
    "Frame",
    "SpriteAtlas",
    "PipelineConfig",
    "PipelineResult",
]

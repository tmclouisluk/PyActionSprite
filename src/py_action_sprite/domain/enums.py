"""Domain enumerations for PyActionSprite."""

from enum import Enum
from typing import Any, Union


class ActionType(str, Enum):
    """Supported 2D character animation actions."""

    RUN = "run"
    JUMP = "jump"
    WALK = "walk"
    IDLE = "idle"
    ATTACK = "attack"
    HURT = "hurt"
    DASH = "dash"

    @classmethod
    def from_str(cls, value: Union[str, "ActionType"]) -> "ActionType":
        """Convert a string or enum instance to ActionType, case-insensitively."""
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower()
        if "." in normalized:
            normalized = normalized.split(".")[-1]
        for member in cls:
            if member.value == normalized or member.name.lower() == normalized:
                return member
        valid = [m.value for m in cls]
        raise ValueError(f"Unknown action '{value}'. Expected one of {valid}")

    @classmethod
    def _missing_(cls, value: Any) -> Any:
        if isinstance(value, str):
            try:
                return cls.from_str(value)
            except ValueError:
                return None
        return None


class EngineType(str, Enum):
    """Animation generation engine backend."""

    ANIMATED_DRAWINGS = "animated_drawings"
    NEURAL_TPS = "neural_tps"
    PROCEDURAL = "procedural"
    COMFYUI = "comfyui"

    @classmethod
    def from_str(cls, value: Union[str, "EngineType"]) -> "EngineType":
        """Convert a string or enum instance to EngineType, case-insensitively."""
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower().replace("-", "_")
        for member in cls:
            if member.value == normalized or member.name.lower() == normalized:
                return member
        valid = [m.value for m in cls]
        raise ValueError(f"Unknown engine type '{value}'. Expected one of {valid}")

    @classmethod
    def _missing_(cls, value: Any) -> Any:
        if isinstance(value, str):
            try:
                return cls.from_str(value)
            except ValueError:
                return None
        return None


class AtlasLayout(str, Enum):
    """Layout strategy for packed sprite sheets (Feature 6.3)."""

    HORIZONTAL_STRIP = "horizontal_strip"
    GRID_MATRIX = "grid"
    VERTICAL_STRIP = "vertical_strip"
    INDIVIDUAL_FRAMES = "individual_frames"

    @classmethod
    def from_str(cls, value: Union[str, "AtlasLayout"]) -> "AtlasLayout":
        """Convert a string, alias, or enum instance to AtlasLayout."""
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower()
        if "." in normalized:
            normalized = normalized.split(".")[-1]
        aliases = {
            "horizontal_strip": cls.HORIZONTAL_STRIP,
            "strip": cls.HORIZONTAL_STRIP,
            "grid": cls.GRID_MATRIX,
            "grid_matrix": cls.GRID_MATRIX,
            "matrix": cls.GRID_MATRIX,
            "vertical_strip": cls.VERTICAL_STRIP,
            "vertical": cls.VERTICAL_STRIP,
            "individual_frames": cls.INDIVIDUAL_FRAMES,
            "frames": cls.INDIVIDUAL_FRAMES,
            "individual": cls.INDIVIDUAL_FRAMES,
        }
        if normalized in aliases:
            return aliases[normalized]
        for member in cls:
            if member.name.lower() == normalized:
                return member
        valid = [m.value for m in cls]
        raise ValueError(f"Unknown atlas layout '{value}'. Expected one of {valid}")

    @classmethod
    def _missing_(cls, value: Any) -> Any:
        if isinstance(value, str):
            try:
                return cls.from_str(value)
            except ValueError:
                return None
        return None


class AnchorMode(str, Enum):
    """Ground-contact baseline anchoring mode (Feature 6.1)."""

    GROUND_BASELINE = "ground_baseline"
    CENTER_PIVOT = "center_pivot"
    CUSTOM_OFFSET = "custom_offset"

    @classmethod
    def from_str(cls, value: Union[str, "AnchorMode"]) -> "AnchorMode":
        """Convert a string or enum instance to AnchorMode, case-insensitively."""
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower()
        if "." in normalized:
            normalized = normalized.split(".")[-1]
        for member in cls:
            if member.value == normalized or member.name.lower() == normalized:
                return member
        valid = [m.value for m in cls]
        raise ValueError(f"Unknown anchor mode '{value}'. Expected one of {valid}")

    @classmethod
    def _missing_(cls, value: Any) -> Any:
        if isinstance(value, str):
            try:
                return cls.from_str(value)
            except ValueError:
                return None
        return None


class JointType(str, Enum):
    """Standard anatomical joint keypoints for 2D character rigging."""

    ROOT = "root"
    PELVIS = "pelvis"
    TORSO = "torso"
    CHEST = "chest"
    NECK = "neck"
    HEAD = "head"
    LEFT_SHOULDER = "left_shoulder"
    LEFT_ELBOW = "left_elbow"
    LEFT_HAND = "left_hand"
    RIGHT_SHOULDER = "right_shoulder"
    RIGHT_ELBOW = "right_elbow"
    RIGHT_HAND = "right_hand"
    LEFT_HIP = "left_hip"
    LEFT_KNEE = "left_knee"
    LEFT_FOOT = "left_foot"
    RIGHT_HIP = "right_hip"
    RIGHT_KNEE = "right_knee"
    RIGHT_FOOT = "right_foot"

    @classmethod
    def from_str(cls, value: str) -> "JointType":
        """Convert a string to JointType, case-insensitively."""
        normalized = value.strip().lower()
        for member in cls:
            if member.value == normalized or member.name.lower() == normalized:
                return member
        valid = [m.value for m in cls]
        raise ValueError(f"Unknown joint type '{value}'. Expected one of {valid}")

    @classmethod
    def _missing_(cls, value: Any) -> Any:
        if isinstance(value, str):
            try:
                return cls.from_str(value)
            except ValueError:
                return None
        return None


class ManifestFormat(str, Enum):
    """Game engine sprite sheet metadata manifest format (Feature 6.4)."""

    GODOT_4 = "godot_4"
    UNITY_ATLAS = "unity_atlas"
    PHASER_ARRAY = "phaser_array"
    PHASER_HASH = "phaser_hash"
    GENERIC_JSON = "generic_json"

    @classmethod
    def from_str(cls, value: Union[str, "ManifestFormat"]) -> "ManifestFormat":
        """Convert an engine string, shorthand, or enum instance to ManifestFormat."""
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower()
        if "." in normalized:
            normalized = normalized.split(".")[-1]
        aliases = {
            "godot": cls.GODOT_4,
            "godot_4": cls.GODOT_4,
            "godot4": cls.GODOT_4,
            "unity": cls.UNITY_ATLAS,
            "unity_atlas": cls.UNITY_ATLAS,
            "phaser": cls.PHASER_ARRAY,
            "phaser_array": cls.PHASER_ARRAY,
            "phaser_hash": cls.PHASER_HASH,
            "generic": cls.GENERIC_JSON,
            "generic_json": cls.GENERIC_JSON,
            "json": cls.GENERIC_JSON,
        }
        if normalized in aliases:
            return aliases[normalized]
        for member in cls:
            if member.name.lower() == normalized:
                return member
        valid = [m.value for m in cls]
        raise ValueError(f"Unknown manifest format '{value}'. Expected one of {valid}")

    @classmethod
    def _missing_(cls, value: Any) -> Any:
        if isinstance(value, str):
            try:
                return cls.from_str(value)
            except ValueError:
                return None
        return None

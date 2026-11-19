"""Game Engine Manifest Generator (Feature 6.4).

Auto-generates industry-standard sprite sheet atlas metadata JSON for major
game engines and web frameworks:
- Godot 4: SpriteFrames resource JSON with frame rectangles, speed, and looping.
- Unity: Sprite Atlas JSON with bounding rects, border padding, and normalized pivot coordinates.
- Phaser 3 / PixiJS: Texture Atlas JSON (Array & Hash formats) with frame geometry and duration.
- Generic: Clean, human-readable JSON schema with full animation attributes.
"""

from abc import ABC, abstractmethod
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import jsonschema

from py_action_sprite.domain.enums import ActionType, AtlasLayout, ManifestFormat
from py_action_sprite.domain.exceptions import ManifestError
from py_action_sprite.domain.models import Frame, SpriteAtlas


# Cyclic actions that loop seamlessly by default
CYCLIC_ACTIONS = {ActionType.RUN, ActionType.WALK, ActionType.IDLE}

# Standard version tag
APP_VERSION = "0.1.0"
APP_NAME = "PyActionSprite"


# ============================================================================
# Formal JSON Schemas for Validation
# ============================================================================

GENERIC_MANIFEST_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["meta", "frames"],
    "properties": {
        "meta": {
            "type": "object",
            "required": [
                "app",
                "version",
                "image",
                "format",
                "size",
                "scale",
                "action",
                "total_frames",
                "fps",
            ],
            "properties": {
                "app": {"type": "string"},
                "version": {"type": "string"},
                "image": {"type": "string"},
                "format": {"type": "string"},
                "size": {
                    "type": "object",
                    "required": ["w", "h"],
                    "properties": {
                        "w": {"type": "integer", "minimum": 1},
                        "h": {"type": "integer", "minimum": 1},
                    },
                },
                "scale": {"type": "string"},
                "action": {"type": "string"},
                "total_frames": {"type": "integer", "minimum": 1},
                "fps": {"type": "number", "minimum": 1},
                "layout": {"type": "string"},
            },
        },
        "frames": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "filename",
                    "frame",
                    "rotated",
                    "trimmed",
                    "spriteSourceSize",
                    "sourceSize",
                    "pivot",
                    "duration_ms",
                ],
                "properties": {
                    "filename": {"type": "string"},
                    "frame": {
                        "type": "object",
                        "required": ["x", "y", "w", "h"],
                        "properties": {
                            "x": {"type": "integer", "minimum": 0},
                            "y": {"type": "integer", "minimum": 0},
                            "w": {"type": "integer", "minimum": 1},
                            "h": {"type": "integer", "minimum": 1},
                        },
                    },
                    "rotated": {"type": "boolean"},
                    "trimmed": {"type": "boolean"},
                    "spriteSourceSize": {
                        "type": "object",
                        "required": ["x", "y", "w", "h"],
                        "properties": {
                            "x": {"type": "integer"},
                            "y": {"type": "integer"},
                            "w": {"type": "integer", "minimum": 1},
                            "h": {"type": "integer", "minimum": 1},
                        },
                    },
                    "sourceSize": {
                        "type": "object",
                        "required": ["w", "h"],
                        "properties": {
                            "w": {"type": "integer", "minimum": 1},
                            "h": {"type": "integer", "minimum": 1},
                        },
                    },
                    "pivot": {
                        "type": "object",
                        "required": ["x", "y"],
                        "properties": {
                            "x": {"type": "number"},
                            "y": {"type": "number"},
                        },
                    },
                    "duration_ms": {"type": "number", "minimum": 0},
                },
            },
        },
    },
}

PHASER_ARRAY_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["frames", "meta"],
    "properties": {
        "frames": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "filename",
                    "frame",
                    "rotated",
                    "trimmed",
                    "spriteSourceSize",
                    "sourceSize",
                ],
                "properties": {
                    "filename": {"type": "string"},
                    "frame": {
                        "type": "object",
                        "required": ["x", "y", "w", "h"],
                        "properties": {
                            "x": {"type": "integer", "minimum": 0},
                            "y": {"type": "integer", "minimum": 0},
                            "w": {"type": "integer", "minimum": 1},
                            "h": {"type": "integer", "minimum": 1},
                        },
                    },
                    "rotated": {"type": "boolean"},
                    "trimmed": {"type": "boolean"},
                    "spriteSourceSize": {
                        "type": "object",
                        "required": ["x", "y", "w", "h"],
                    },
                    "sourceSize": {
                        "type": "object",
                        "required": ["w", "h"],
                    },
                    "pivot": {
                        "type": "object",
                        "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                    },
                    "duration": {"type": "number"},
                },
            },
        },
        "meta": {
            "type": "object",
            "required": ["app", "version", "image", "format", "size", "scale"],
            "properties": {
                "app": {"type": "string"},
                "version": {"type": "string"},
                "image": {"type": "string"},
                "format": {"type": "string"},
                "size": {
                    "type": "object",
                    "required": ["w", "h"],
                    "properties": {
                        "w": {"type": "integer", "minimum": 1},
                        "h": {"type": "integer", "minimum": 1},
                    },
                },
                "scale": {"type": "string"},
            },
        },
    },
}

PHASER_HASH_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["frames", "meta"],
    "properties": {
        "frames": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "required": [
                    "frame",
                    "rotated",
                    "trimmed",
                    "spriteSourceSize",
                    "sourceSize",
                ],
                "properties": {
                    "frame": {
                        "type": "object",
                        "required": ["x", "y", "w", "h"],
                        "properties": {
                            "x": {"type": "integer", "minimum": 0},
                            "y": {"type": "integer", "minimum": 0},
                            "w": {"type": "integer", "minimum": 1},
                            "h": {"type": "integer", "minimum": 1},
                        },
                    },
                    "rotated": {"type": "boolean"},
                    "trimmed": {"type": "boolean"},
                    "spriteSourceSize": {
                        "type": "object",
                        "required": ["x", "y", "w", "h"],
                    },
                    "sourceSize": {
                        "type": "object",
                        "required": ["w", "h"],
                    },
                    "pivot": {
                        "type": "object",
                        "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                    },
                    "duration": {"type": "number"},
                },
            },
        },
        "meta": {
            "type": "object",
            "required": ["app", "version", "image", "format", "size", "scale"],
            "properties": {
                "app": {"type": "string"},
                "version": {"type": "string"},
                "image": {"type": "string"},
                "format": {"type": "string"},
                "size": {
                    "type": "object",
                    "required": ["w", "h"],
                    "properties": {
                        "w": {"type": "integer", "minimum": 1},
                        "h": {"type": "integer", "minimum": 1},
                    },
                },
                "scale": {"type": "string"},
            },
        },
    },
}

GODOT_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["animations", "meta"],
    "properties": {
        "animations": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["name", "speed", "loop", "frames"],
                "properties": {
                    "name": {"type": "string"},
                    "speed": {"type": "number", "minimum": 0.1},
                    "loop": {"type": "boolean"},
                    "frames": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["index", "texture", "region", "rect", "duration"],
                            "properties": {
                                "index": {"type": "integer", "minimum": 0},
                                "texture": {"type": "string"},
                                "region": {
                                    "type": "object",
                                    "required": ["x", "y", "w", "h"],
                                    "properties": {
                                        "x": {"type": "integer", "minimum": 0},
                                        "y": {"type": "integer", "minimum": 0},
                                        "w": {"type": "integer", "minimum": 1},
                                        "h": {"type": "integer", "minimum": 1},
                                    },
                                },
                                "rect": {
                                    "type": "array",
                                    "items": {"type": "integer"},
                                    "minItems": 4,
                                    "maxItems": 4,
                                },
                                "duration": {"type": "number", "minimum": 0.0},
                            },
                        },
                    },
                },
            },
        },
        "meta": {
            "type": "object",
            "required": ["app", "version", "engine", "image", "size"],
            "properties": {
                "app": {"type": "string"},
                "version": {"type": "string"},
                "engine": {"type": "string"},
                "image": {"type": "string"},
                "size": {
                    "type": "object",
                    "required": ["w", "h"],
                    "properties": {
                        "w": {"type": "integer", "minimum": 1},
                        "h": {"type": "integer", "minimum": 1},
                    },
                },
                "fps": {"type": "number"},
            },
        },
    },
}

UNITY_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["meta", "sprites"],
    "properties": {
        "meta": {
            "type": "object",
            "required": ["app", "version", "engine", "image", "size", "fps", "action"],
            "properties": {
                "app": {"type": "string"},
                "version": {"type": "string"},
                "engine": {"type": "string"},
                "image": {"type": "string"},
                "size": {
                    "type": "object",
                    "required": ["w", "h"],
                    "properties": {
                        "w": {"type": "integer", "minimum": 1},
                        "h": {"type": "integer", "minimum": 1},
                    },
                },
                "scale": {"type": "number"},
                "fps": {"type": "number"},
                "action": {"type": "string"},
            },
        },
        "sprites": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "rect", "bounds", "pivot", "border"],
                "properties": {
                    "name": {"type": "string"},
                    "rect": {
                        "type": "object",
                        "required": ["x", "y", "w", "h"],
                        "properties": {
                            "x": {"type": "integer", "minimum": 0},
                            "y": {"type": "integer", "minimum": 0},
                            "w": {"type": "integer", "minimum": 1},
                            "h": {"type": "integer", "minimum": 1},
                        },
                    },
                    "bounds": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "pivot": {
                        "type": "object",
                        "required": ["x", "y"],
                        "properties": {
                            "x": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                            "y": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        },
                    },
                    "border": {
                        "type": "object",
                        "required": ["left", "bottom", "right", "top"],
                        "properties": {
                            "left": {"type": "integer", "minimum": 0},
                            "bottom": {"type": "integer", "minimum": 0},
                            "right": {"type": "integer", "minimum": 0},
                            "top": {"type": "integer", "minimum": 0},
                        },
                    },
                    "alignment": {"type": ["string", "integer"]},
                },
            },
        },
    },
}

FORMAT_SCHEMAS: Dict[ManifestFormat, Dict[str, Any]] = {
    ManifestFormat.GENERIC_JSON: GENERIC_MANIFEST_SCHEMA,
    ManifestFormat.PHASER_ARRAY: PHASER_ARRAY_SCHEMA,
    ManifestFormat.PHASER_HASH: PHASER_HASH_SCHEMA,
    ManifestFormat.GODOT_4: GODOT_SCHEMA,
    ManifestFormat.UNITY_ATLAS: UNITY_SCHEMA,
}


# ============================================================================
# Manifest Adapters
# ============================================================================

class IManifestAdapter(ABC):
    """Abstract interface for game engine sprite sheet manifest generators."""

    @abstractmethod
    def generate(
        self,
        atlas: SpriteAtlas,
        image_name: Optional[str] = None,
        action: Optional[Union[ActionType, str]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Generate manifest dictionary conforming to the target engine schema."""
        pass


class BaseManifestAdapter(IManifestAdapter):
    """Base adapter providing shared normalization and geometry resolution."""

    def _validate_atlas(self, atlas: SpriteAtlas) -> None:
        """Validate that atlas contains frames and non-zero dimensions."""
        if not atlas.frames:
            raise ManifestError("Cannot generate manifest from an atlas with zero frames")
        if atlas.width <= 0 or atlas.height <= 0:
            raise ManifestError(f"Atlas has invalid dimensions: ({atlas.width}, {atlas.height})")

    def _resolve_image_name(
        self,
        atlas: SpriteAtlas,
        image_name: Optional[str],
        action: Optional[Union[ActionType, str]],
    ) -> str:
        """Determine the sprite sheet image filename referenced in metadata."""
        if image_name:
            return image_name
        act_str = self._resolve_action_name(action)
        return f"{act_str}_atlas.png" if act_str != "default" else "sprite_sheet.png"

    def _resolve_action_name(self, action: Optional[Union[ActionType, str]]) -> str:
        """Extract string name from action parameter."""
        if action is None:
            return "default"
        if isinstance(action, ActionType):
            return action.value
        return str(action).strip().lower()

    def _get_frame_bbox(self, frame: Frame) -> Tuple[int, int, int, int]:
        """Retrieve (x, y, w, h) bounding box for frame in atlas canvas."""
        if frame.bbox is not None:
            return frame.bbox
        return (0, 0, frame.width, frame.height)

    def _normalize_pivot(
        self,
        pivot: Optional[Tuple[float, float]],
        default: Tuple[float, float],
    ) -> Tuple[float, float]:
        """Validate and return normalized pivot coordinates (x, y) in [0, 1]."""
        p = pivot if pivot is not None else default
        px, py = p
        if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
            raise ManifestError(
                f"Normalized pivot coordinates must be in [0.0, 1.0], got ({px}, {py})"
            )
        return (float(px), float(py))


class GenericManifestAdapter(BaseManifestAdapter):
    """Adapter for human-readable Generic JSON schema (Spec Section 3.2)."""

    def generate(
        self,
        atlas: SpriteAtlas,
        image_name: Optional[str] = None,
        action: Optional[Union[ActionType, str]] = None,
        frame_prefix: str = "frame_",
        pivot: Optional[Tuple[float, float]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Generate human-readable Generic JSON manifest."""
        self._validate_atlas(atlas)
        img_name = self._resolve_image_name(atlas, image_name, action)
        act_name = self._resolve_action_name(action)
        px, py = self._normalize_pivot(pivot, default=(0.5, 0.95))

        frame_list = []
        for f in atlas.frames:
            bx, by, bw, bh = self._get_frame_bbox(f)
            frame_entry = {
                "filename": f"{frame_prefix}{f.index:03d}.png",
                "frame": {"x": int(bx), "y": int(by), "w": int(bw), "h": int(bh)},
                "rotated": False,
                "trimmed": False,
                "spriteSourceSize": {"x": 0, "y": 0, "w": int(bw), "h": int(bh)},
                "sourceSize": {"w": int(bw), "h": int(bh)},
                "pivot": {"x": round(px, 4), "y": round(py, 4)},
                "duration_ms": round(f.duration_ms, 2),
            }
            frame_list.append(frame_entry)

        meta = {
            "app": APP_NAME,
            "version": APP_VERSION,
            "image": img_name,
            "format": "RGBA8888",
            "size": {"w": int(atlas.width), "h": int(atlas.height)},
            "scale": "1",
            "action": act_name,
            "total_frames": int(atlas.total_frames),
            "fps": int(atlas.fps),
        }
        if hasattr(atlas, "layout") and atlas.layout:
            meta["layout"] = atlas.layout.value

        return {
            "meta": meta,
            "frames": frame_list,
        }


class GodotManifestAdapter(BaseManifestAdapter):
    """Adapter for Godot 4 SpriteFrames resource JSON."""

    def generate(
        self,
        atlas: SpriteAtlas,
        image_name: Optional[str] = None,
        action: Optional[Union[ActionType, str]] = None,
        loop: Optional[bool] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Generate Godot 4 SpriteFrames resource JSON manifest."""
        self._validate_atlas(atlas)
        img_name = self._resolve_image_name(atlas, image_name, action)
        act_name = self._resolve_action_name(action)

        # Infer loop default from action if not explicitly supplied
        if loop is not None:
            is_looping = bool(loop)
        else:
            try:
                resolved_act = ActionType.from_str(act_name)
                is_looping = resolved_act in CYCLIC_ACTIONS
            except Exception:
                is_looping = True

        frames_data = []
        for f in atlas.frames:
            bx, by, bw, bh = self._get_frame_bbox(f)
            frames_data.append(
                {
                    "index": int(f.index),
                    "texture": img_name,
                    "region": {"x": int(bx), "y": int(by), "w": int(bw), "h": int(bh)},
                    "rect": [int(bx), int(by), int(bw), int(bh)],
                    "duration": 1.0,
                }
            )

        return {
            "animations": [
                {
                    "name": act_name,
                    "speed": float(atlas.fps),
                    "loop": is_looping,
                    "frames": frames_data,
                }
            ],
            "meta": {
                "app": APP_NAME,
                "version": APP_VERSION,
                "engine": "godot_4",
                "image": img_name,
                "size": {"w": int(atlas.width), "h": int(atlas.height)},
                "fps": float(atlas.fps),
            },
        }


class UnityManifestAdapter(BaseManifestAdapter):
    """Adapter for Unity Sprite Atlas JSON manifest."""

    def generate(
        self,
        atlas: SpriteAtlas,
        image_name: Optional[str] = None,
        action: Optional[Union[ActionType, str]] = None,
        frame_prefix: str = "frame_",
        pivot: Optional[Tuple[float, float]] = None,
        border: Optional[Tuple[int, int, int, int]] = None,
        alignment: Union[str, int] = "Custom",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Generate Unity Sprite Atlas JSON manifest."""
        self._validate_atlas(atlas)
        img_name = self._resolve_image_name(atlas, image_name, action)
        act_name = self._resolve_action_name(action)
        px, py = self._normalize_pivot(pivot, default=(0.5, 0.0))

        # Border margins: (left, bottom, right, top)
        b = border if border is not None else (0, 0, 0, 0)
        if len(b) != 4 or any(v < 0 for v in b):
            raise ManifestError(
                f"Unity border padding must be 4 non-negative integers (left, bottom, right, top), got {b}"
            )
        border_dict = {
            "left": int(b[0]),
            "bottom": int(b[1]),
            "right": int(b[2]),
            "top": int(b[3]),
        }

        sprites_data = []
        for f in atlas.frames:
            bx, by, bw, bh = self._get_frame_bbox(f)
            sprites_data.append(
                {
                    "name": f"{frame_prefix}{f.index:03d}",
                    "rect": {"x": int(bx), "y": int(by), "w": int(bw), "h": int(bh)},
                    "bounds": [int(bx), int(by), int(bw), int(bh)],
                    "pivot": {"x": round(px, 4), "y": round(py, 4)},
                    "border": border_dict,
                    "alignment": alignment,
                }
            )

        return {
            "meta": {
                "app": APP_NAME,
                "version": APP_VERSION,
                "engine": "unity",
                "image": img_name,
                "size": {"w": int(atlas.width), "h": int(atlas.height)},
                "scale": 1.0,
                "fps": float(atlas.fps),
                "action": act_name,
            },
            "sprites": sprites_data,
        }


class PhaserManifestAdapter(BaseManifestAdapter):
    """Adapter for Phaser 3 / PixiJS Texture Atlas JSON (Array & Hash formats)."""

    def __init__(self, format_type: Union[ManifestFormat, str] = ManifestFormat.PHASER_ARRAY) -> None:
        super().__init__()
        resolved = ManifestFormat.from_str(format_type)
        if resolved not in (ManifestFormat.PHASER_ARRAY, ManifestFormat.PHASER_HASH):
            resolved = ManifestFormat.PHASER_ARRAY
        self.format_type = resolved

    def generate(
        self,
        atlas: SpriteAtlas,
        image_name: Optional[str] = None,
        action: Optional[Union[ActionType, str]] = None,
        frame_prefix: str = "frame_",
        pivot: Optional[Tuple[float, float]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Generate Phaser 3 / PixiJS Texture Atlas JSON manifest."""
        self._validate_atlas(atlas)
        img_name = self._resolve_image_name(atlas, image_name, action)
        px, py = self._normalize_pivot(pivot, default=(0.5, 0.5))

        frames_array = []
        frames_hash: Dict[str, Any] = {}

        for f in atlas.frames:
            bx, by, bw, bh = self._get_frame_bbox(f)
            filename = f"{frame_prefix}{f.index:03d}.png"
            frame_data = {
                "filename": filename,
                "frame": {"x": int(bx), "y": int(by), "w": int(bw), "h": int(bh)},
                "rotated": False,
                "trimmed": False,
                "spriteSourceSize": {"x": 0, "y": 0, "w": int(bw), "h": int(bh)},
                "sourceSize": {"w": int(bw), "h": int(bh)},
                "pivot": {"x": round(px, 4), "y": round(py, 4)},
                "duration": round(f.duration_ms, 2),
            }

            if self.format_type == ManifestFormat.PHASER_HASH:
                hash_entry = dict(frame_data)
                del hash_entry["filename"]
                frames_hash[filename] = hash_entry
            else:
                frames_array.append(frame_data)

        meta = {
            "app": APP_NAME,
            "version": APP_VERSION,
            "image": img_name,
            "format": "RGBA8888",
            "size": {"w": int(atlas.width), "h": int(atlas.height)},
            "scale": "1",
        }

        if self.format_type == ManifestFormat.PHASER_HASH:
            return {"frames": frames_hash, "meta": meta}
        return {"frames": frames_array, "meta": meta}


# ============================================================================
# High-Level ManifestGenerator Facade
# ============================================================================

class ManifestGenerator:
    """Game Engine Manifest Generator Orchestrator (Feature 6.4).

    Provides unified generation, validation, and export of sprite sheet metadata
    for Godot 4, Unity, Phaser 3 / PixiJS, and Generic JSON.
    """

    def __init__(self, default_format: Union[ManifestFormat, str] = ManifestFormat.GENERIC_JSON) -> None:
        self.default_format = ManifestFormat.from_str(default_format)
        self._adapters: Dict[ManifestFormat, BaseManifestAdapter] = {
            ManifestFormat.GODOT_4: GodotManifestAdapter(),
            ManifestFormat.UNITY_ATLAS: UnityManifestAdapter(),
            ManifestFormat.PHASER_ARRAY: PhaserManifestAdapter(ManifestFormat.PHASER_ARRAY),
            ManifestFormat.PHASER_HASH: PhaserManifestAdapter(ManifestFormat.PHASER_HASH),
            ManifestFormat.GENERIC_JSON: GenericManifestAdapter(),
        }

    def register_adapter(
        self,
        format_type: Union[ManifestFormat, str],
        adapter: BaseManifestAdapter,
    ) -> None:
        """Register a custom manifest adapter for a format."""
        resolved = ManifestFormat.from_str(format_type)
        self._adapters[resolved] = adapter

    def get_adapter(self, format_type: Union[ManifestFormat, str]) -> BaseManifestAdapter:
        """Retrieve the adapter for the requested manifest format."""
        try:
            resolved = ManifestFormat.from_str(format_type)
        except Exception as e:
            raise ManifestError(f"Unsupported manifest format '{format_type}': {e}") from e

        if resolved not in self._adapters:
            raise ManifestError(f"No adapter registered for manifest format '{resolved}'")
        return self._adapters[resolved]

    def generate(
        self,
        atlas: SpriteAtlas,
        format: Optional[Union[ManifestFormat, str]] = None,
        image_name: Optional[str] = None,
        action: Optional[Union[ActionType, str]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Generate manifest dictionary for the given SpriteAtlas."""
        target_fmt = format if format is not None else self.default_format
        adapter = self.get_adapter(target_fmt)
        return adapter.generate(
            atlas=atlas,
            image_name=image_name,
            action=action,
            **kwargs,
        )

    def save(
        self,
        atlas: SpriteAtlas,
        output_path: Union[str, Path],
        format: Optional[Union[ManifestFormat, str]] = None,
        image_name: Optional[str] = None,
        action: Optional[Union[ActionType, str]] = None,
        indent: int = 2,
        **kwargs: Any,
    ) -> Path:
        """Generate and save manifest JSON file to disk.

        Args:
            atlas: SpriteAtlas to export metadata for.
            output_path: Target destination path for .json manifest.
            format: Target game engine format.
            image_name: Optional sprite sheet PNG filename.
            action: Optional action type or name.
            indent: JSON indentation spaces (default 2).
            **kwargs: Extra arguments forwarded to the adapter.

        Returns:
            Path to the saved JSON file.

        Raises:
            ManifestError: If generating or writing manifest fails.
        """
        manifest_dict = self.generate(
            atlas=atlas,
            format=format,
            image_name=image_name,
            action=action,
            **kwargs,
        )

        out_path = Path(output_path)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(manifest_dict, f, indent=indent, ensure_ascii=False)
        except Exception as e:
            raise ManifestError(f"Failed to save manifest to {out_path}: {e}") from e

        return out_path

    def validate(
        self,
        manifest: Dict[str, Any],
        format: Optional[Union[ManifestFormat, str]] = None,
    ) -> bool:
        """Validate a generated manifest against its formal JSON schema.

        Args:
            manifest: Manifest dictionary to validate.
            format: Format schema to validate against.

        Returns:
            True if valid.

        Raises:
            ManifestError: If manifest does not conform to the schema.
        """
        target_fmt = ManifestFormat.from_str(format if format is not None else self.default_format)
        schema = FORMAT_SCHEMAS.get(target_fmt)
        if schema is None:
            raise ManifestError(f"No formal schema defined for format {target_fmt}")

        try:
            jsonschema.validate(instance=manifest, schema=schema)
            return True
        except jsonschema.ValidationError as e:
            raise ManifestError(f"Manifest failed schema validation for {target_fmt}: {e.message}") from e

    # -----------------------------------------------------------------------
    # Convenience Export Helpers
    # -----------------------------------------------------------------------

    def export_godot(
        self,
        atlas: SpriteAtlas,
        output_path: Union[str, Path],
        image_name: Optional[str] = None,
        action: Optional[Union[ActionType, str]] = None,
        loop: Optional[bool] = None,
        **kwargs: Any,
    ) -> Path:
        """Convenience method to export Godot 4 SpriteFrames manifest."""
        return self.save(
            atlas=atlas,
            output_path=output_path,
            format=ManifestFormat.GODOT_4,
            image_name=image_name,
            action=action,
            loop=loop,
            **kwargs,
        )

    def export_unity(
        self,
        atlas: SpriteAtlas,
        output_path: Union[str, Path],
        image_name: Optional[str] = None,
        action: Optional[Union[ActionType, str]] = None,
        pivot: Optional[Tuple[float, float]] = None,
        border: Optional[Tuple[int, int, int, int]] = None,
        **kwargs: Any,
    ) -> Path:
        """Convenience method to export Unity Sprite Atlas manifest."""
        return self.save(
            atlas=atlas,
            output_path=output_path,
            format=ManifestFormat.UNITY_ATLAS,
            image_name=image_name,
            action=action,
            pivot=pivot,
            border=border,
            **kwargs,
        )

    def export_phaser(
        self,
        atlas: SpriteAtlas,
        output_path: Union[str, Path],
        format_type: Union[ManifestFormat, str] = ManifestFormat.PHASER_ARRAY,
        image_name: Optional[str] = None,
        action: Optional[Union[ActionType, str]] = None,
        **kwargs: Any,
    ) -> Path:
        """Convenience method to export Phaser 3 / PixiJS Texture Atlas manifest."""
        return self.save(
            atlas=atlas,
            output_path=output_path,
            format=format_type,
            image_name=image_name,
            action=action,
            **kwargs,
        )

    def export_generic(
        self,
        atlas: SpriteAtlas,
        output_path: Union[str, Path],
        image_name: Optional[str] = None,
        action: Optional[Union[ActionType, str]] = None,
        **kwargs: Any,
    ) -> Path:
        """Convenience method to export Generic JSON manifest."""
        return self.save(
            atlas=atlas,
            output_path=output_path,
            format=ManifestFormat.GENERIC_JSON,
            image_name=image_name,
            action=action,
            **kwargs,
        )

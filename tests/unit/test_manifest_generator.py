"""Unit tests for Phase 7: Game Engine Manifest Generator (Feature 6.4).

Validates auto-generated industry-standard sprite sheet atlas metadata JSON
for major game engines (Godot 4, Unity, Phaser 3 / PixiJS Array & Hash, Generic JSON)
against formal JSON schemas and domain specifications.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jsonschema
import numpy as np
import pytest
from PIL import Image

from py_action_sprite.core.packer.atlas_packer import AtlasPacker
from py_action_sprite.core.packer.manifest import (
    BaseManifestAdapter,
    GenericManifestAdapter,
    GodotManifestAdapter,
    IManifestAdapter,
    ManifestGenerator,
    PhaserManifestAdapter,
    UnityManifestAdapter,
)
from py_action_sprite.domain.enums import ActionType, AtlasLayout, ManifestFormat
from py_action_sprite.domain.exceptions import ManifestError
from py_action_sprite.domain.models import Frame, SpriteAtlas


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


# ============================================================================
# Fixtures & Helpers
# ============================================================================

def make_test_atlas(
    num_frames: int = 8,
    frame_size: Tuple[int, int] = (64, 96),
    layout: AtlasLayout = AtlasLayout.HORIZONTAL_STRIP,
    fps: int = 12,
) -> SpriteAtlas:
    """Create a synthetic SpriteAtlas using AtlasPacker."""
    w, h = frame_size
    frames = []
    duration_ms = round(1000.0 / fps, 2)
    for i in range(num_frames):
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        arr[:, :, 0] = (i * 30) % 256
        arr[:, :, 1] = 128
        arr[:, :, 2] = 200
        arr[:, :, 3] = 255
        frames.append(
            Frame(
                index=i,
                image=arr,
                duration_ms=duration_ms,
                anchor_offset=(0.0, 0.0),
            )
        )
    packer = AtlasPacker()
    return packer.pack(frames, layout=layout, fps=fps)


# ============================================================================
# 1. Architecture & Interface Tests
# ============================================================================

class TestManifestArchitecture:
    """Tests verifying architecture contracts, interfaces, and adapter polymorphism."""

    def test_adapters_inherit_from_base(self):
        assert issubclass(GenericManifestAdapter, BaseManifestAdapter)
        assert issubclass(GodotManifestAdapter, BaseManifestAdapter)
        assert issubclass(UnityManifestAdapter, BaseManifestAdapter)
        assert issubclass(PhaserManifestAdapter, BaseManifestAdapter)
        assert issubclass(BaseManifestAdapter, IManifestAdapter)

    def test_generator_instantiation(self):
        generator = ManifestGenerator()
        assert generator is not None

    def test_get_adapter_by_enum_and_string(self):
        generator = ManifestGenerator()

        assert isinstance(generator.get_adapter(ManifestFormat.GODOT_4), GodotManifestAdapter)
        assert isinstance(generator.get_adapter("godot"), GodotManifestAdapter)
        assert isinstance(generator.get_adapter("godot_4"), GodotManifestAdapter)

        assert isinstance(generator.get_adapter(ManifestFormat.UNITY_ATLAS), UnityManifestAdapter)
        assert isinstance(generator.get_adapter("unity"), UnityManifestAdapter)

        assert isinstance(generator.get_adapter(ManifestFormat.PHASER_ARRAY), PhaserManifestAdapter)
        assert isinstance(generator.get_adapter("phaser"), PhaserManifestAdapter)
        assert isinstance(generator.get_adapter(ManifestFormat.PHASER_HASH), PhaserManifestAdapter)
        assert isinstance(generator.get_adapter("phaser_hash"), PhaserManifestAdapter)

        assert isinstance(generator.get_adapter(ManifestFormat.GENERIC_JSON), GenericManifestAdapter)
        assert isinstance(generator.get_adapter("generic"), GenericManifestAdapter)

    def test_unknown_format_raises_manifest_error(self):
        generator = ManifestGenerator()
        with pytest.raises((ManifestError, ValueError)):
            generator.get_adapter("unreal_engine_5")


# ============================================================================
# 2. GenericManifestAdapter Tests (Spec 3.2 & Feature 6.4)
# ============================================================================

class TestGenericManifestAdapter:
    """Tests for GenericManifestAdapter against specification schema."""

    def test_generic_manifest_matches_schema(self):
        atlas = make_test_atlas(num_frames=8, frame_size=(64, 96), fps=12)
        adapter = GenericManifestAdapter()
        manifest = adapter.generate(
            atlas,
            image_name="fox_run_atlas.png",
            action=ActionType.RUN,
        )

        jsonschema.validate(instance=manifest, schema=GENERIC_MANIFEST_SCHEMA)

    def test_generic_manifest_meta_fields(self):
        atlas = make_test_atlas(num_frames=8, frame_size=(64, 96), fps=16)
        adapter = GenericManifestAdapter()
        manifest = adapter.generate(
            atlas,
            image_name="test_fox.png",
            action="run",
        )

        meta = manifest["meta"]
        assert meta["app"] == "PyActionSprite"
        assert meta["version"] == "0.1.0"
        assert meta["image"] == "test_fox.png"
        assert meta["format"] == "RGBA8888"
        assert meta["size"] == {"w": atlas.width, "h": atlas.height}
        assert meta["scale"] == "1"
        assert meta["action"] == "run"
        assert meta["total_frames"] == 8
        assert meta["fps"] == 16

    def test_generic_manifest_frame_rectangles(self):
        atlas = make_test_atlas(num_frames=4, frame_size=(32, 48), fps=10)
        adapter = GenericManifestAdapter()
        manifest = adapter.generate(atlas, image_name="atlas.png")

        frames = manifest["frames"]
        assert len(frames) == 4

        for i, f in enumerate(frames):
            assert f["filename"] == f"frame_{i:03d}.png"
            assert f["frame"]["x"] == i * 32
            assert f["frame"]["y"] == 0
            assert f["frame"]["w"] == 32
            assert f["frame"]["h"] == 48
            assert f["rotated"] is False
            assert f["trimmed"] is False
            assert f["sourceSize"] == {"w": 32, "h": 48}
            assert f["pivot"] == {"x": 0.5, "y": 0.95}
            assert pytest.approx(f["duration_ms"], 0.1) == 100.0


# ============================================================================
# 3. GodotManifestAdapter Tests (Godot 4 SpriteFrames)
# ============================================================================

class TestGodotManifestAdapter:
    """Tests for GodotManifestAdapter (Godot 4 SpriteFrames)."""

    def test_godot_manifest_matches_schema(self):
        atlas = make_test_atlas(num_frames=6, frame_size=(40, 60), fps=12)
        adapter = GodotManifestAdapter()
        manifest = adapter.generate(
            atlas,
            image_name="fox_jump.png",
            action=ActionType.JUMP,
        )

        jsonschema.validate(instance=manifest, schema=GODOT_SCHEMA)

    def test_godot_animation_properties(self):
        atlas = make_test_atlas(num_frames=8, frame_size=(50, 50), fps=15)
        adapter = GodotManifestAdapter()

        # Cyclic action defaults to loop=True
        run_manifest = adapter.generate(atlas, image_name="fox.png", action=ActionType.RUN)
        anim_run = run_manifest["animations"][0]
        assert anim_run["name"] == "run"
        assert anim_run["speed"] == 15.0
        assert anim_run["loop"] is True
        assert len(anim_run["frames"]) == 8

        # Non-cyclic action defaults to loop=False
        jump_manifest = adapter.generate(atlas, image_name="fox.png", action=ActionType.JUMP)
        anim_jump = jump_manifest["animations"][0]
        assert anim_jump["name"] == "jump"
        assert anim_jump["loop"] is False

        # Explicit loop override
        override_manifest = adapter.generate(
            atlas, image_name="fox.png", action=ActionType.JUMP, loop=True
        )
        assert override_manifest["animations"][0]["loop"] is True

    def test_godot_frame_region_and_rect(self):
        atlas = make_test_atlas(num_frames=4, frame_size=(30, 40), fps=12)
        adapter = GodotManifestAdapter()
        manifest = adapter.generate(atlas, image_name="sheet.png", action="walk")

        frames = manifest["animations"][0]["frames"]
        assert len(frames) == 4
        for i, f in enumerate(frames):
            assert f["index"] == i
            assert f["texture"] == "sheet.png"
            assert f["region"] == {"x": i * 30, "y": 0, "w": 30, "h": 40}
            assert f["rect"] == [i * 30, 0, 30, 40]
            assert f["duration"] == 1.0


# ============================================================================
# 4. UnityManifestAdapter Tests (Unity Sprite Atlas)
# ============================================================================

class TestUnityManifestAdapter:
    """Tests for UnityManifestAdapter (Unity Sprite Atlas JSON)."""

    def test_unity_manifest_matches_schema(self):
        atlas = make_test_atlas(num_frames=8, frame_size=(64, 64), fps=12)
        adapter = UnityManifestAdapter()
        manifest = adapter.generate(
            atlas,
            image_name="fox_atlas.png",
            action=ActionType.RUN,
        )

        jsonschema.validate(instance=manifest, schema=UNITY_SCHEMA)

    def test_unity_sprite_attributes(self):
        atlas = make_test_atlas(num_frames=4, frame_size=(50, 70), fps=10)
        adapter = UnityManifestAdapter()
        manifest = adapter.generate(
            atlas,
            image_name="char.png",
            action="idle",
            pivot=(0.5, 0.0),
            border=(2, 2, 2, 2),
        )

        sprites = manifest["sprites"]
        assert len(sprites) == 4

        for i, s in enumerate(sprites):
            assert s["name"] == f"frame_{i:03d}"
            assert s["rect"] == {"x": i * 50, "y": 0, "w": 50, "h": 70}
            assert s["bounds"] == [i * 50, 0, 50, 70]
            assert s["pivot"] == {"x": 0.5, "y": 0.0}
            assert s["border"] == {"left": 2, "bottom": 2, "right": 2, "top": 2}
            assert s["alignment"] == "Custom"

    def test_unity_pivot_normalization_validation(self):
        atlas = make_test_atlas(num_frames=2, frame_size=(30, 30))
        adapter = UnityManifestAdapter()

        # Valid pivots within [0, 1]
        m1 = adapter.generate(atlas, pivot=(0.0, 1.0))
        assert m1["sprites"][0]["pivot"] == {"x": 0.0, "y": 1.0}

        # Out-of-range pivot raises ManifestError
        with pytest.raises(ManifestError):
            adapter.generate(atlas, pivot=(1.5, 0.5))
        with pytest.raises(ManifestError):
            adapter.generate(atlas, pivot=(0.5, -0.1))


# ============================================================================
# 5. PhaserManifestAdapter Tests (Array & Hash Formats)
# ============================================================================

class TestPhaserManifestAdapter:
    """Tests for PhaserManifestAdapter (Phaser 3 / PixiJS)."""

    def test_phaser_array_matches_schema(self):
        atlas = make_test_atlas(num_frames=8, frame_size=(48, 64), fps=12)
        adapter = PhaserManifestAdapter(format_type=ManifestFormat.PHASER_ARRAY)
        manifest = adapter.generate(
            atlas,
            image_name="fox_run.png",
            action=ActionType.RUN,
        )

        jsonschema.validate(instance=manifest, schema=PHASER_ARRAY_SCHEMA)
        assert isinstance(manifest["frames"], list)
        assert len(manifest["frames"]) == 8

    def test_phaser_hash_matches_schema(self):
        atlas = make_test_atlas(num_frames=8, frame_size=(48, 64), fps=12)
        adapter = PhaserManifestAdapter(format_type=ManifestFormat.PHASER_HASH)
        manifest = adapter.generate(
            atlas,
            image_name="fox_run.png",
            action=ActionType.RUN,
        )

        jsonschema.validate(instance=manifest, schema=PHASER_HASH_SCHEMA)
        assert isinstance(manifest["frames"], dict)
        assert len(manifest["frames"]) == 8
        assert "frame_000.png" in manifest["frames"]

    def test_phaser_frame_coordinates_and_duration(self):
        atlas = make_test_atlas(num_frames=4, frame_size=(32, 32), fps=20)
        adapter = PhaserManifestAdapter(format_type=ManifestFormat.PHASER_ARRAY)
        manifest = adapter.generate(atlas, image_name="sheet.png")

        frames = manifest["frames"]
        for i, f in enumerate(frames):
            assert f["filename"] == f"frame_{i:03d}.png"
            assert f["frame"] == {"x": i * 32, "y": 0, "w": 32, "h": 32}
            assert f["rotated"] is False
            assert f["trimmed"] is False
            assert f["spriteSourceSize"] == {"x": 0, "y": 0, "w": 32, "h": 32}
            assert f["sourceSize"] == {"w": 32, "h": 32}
            assert pytest.approx(f["duration"], 0.1) == 50.0  # 1000 / 20 fps = 50ms


# ============================================================================
# 6. ManifestGenerator Orchestrator & Multi-Layout Tests
# ============================================================================

class TestManifestGeneratorOrchestrator:
    """Tests for the high-level ManifestGenerator orchestrator."""

    @pytest.mark.parametrize(
        "fmt",
        [
            ManifestFormat.GODOT_4,
            ManifestFormat.UNITY_ATLAS,
            ManifestFormat.PHASER_ARRAY,
            ManifestFormat.PHASER_HASH,
            ManifestFormat.GENERIC_JSON,
            "godot",
            "unity",
            "phaser",
            "phaser_hash",
            "generic",
        ],
    )
    def test_generator_supports_all_formats(self, fmt):
        atlas = make_test_atlas(num_frames=4, frame_size=(32, 48))
        generator = ManifestGenerator()
        manifest = generator.generate(atlas, format=fmt, image_name="atlas.png")
        assert isinstance(manifest, dict)
        assert "meta" in manifest or "animations" in manifest

    @pytest.mark.parametrize(
        "layout",
        [
            AtlasLayout.HORIZONTAL_STRIP,
            AtlasLayout.GRID_MATRIX,
            AtlasLayout.VERTICAL_STRIP,
        ],
    )
    def test_manifest_with_different_atlas_layouts(self, layout):
        atlas = make_test_atlas(num_frames=6, frame_size=(40, 50), layout=layout)
        generator = ManifestGenerator()

        manifest = generator.generate(
            atlas,
            format=ManifestFormat.GENERIC_JSON,
            image_name="test_layout.png",
        )

        frames = manifest["frames"]
        assert len(frames) == 6
        # Verify bboxes match atlas frame bboxes
        for frame_dict, atlas_frame in zip(frames, atlas.frames):
            bx, by, bw, bh = atlas_frame.bbox
            assert frame_dict["frame"] == {"x": bx, "y": by, "w": bw, "h": bh}

    def test_save_manifest_writes_valid_json(self, tmp_path):
        atlas = make_test_atlas(num_frames=4, frame_size=(30, 30))
        generator = ManifestGenerator()
        out_file = tmp_path / "subdir" / "manifest.json"

        saved_path = generator.save(
            atlas=atlas,
            output_path=out_file,
            format=ManifestFormat.GODOT_4,
            image_name="sheet.png",
            action="run",
        )

        assert saved_path == out_file
        assert out_file.exists()

        with open(out_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        jsonschema.validate(instance=data, schema=GODOT_SCHEMA)

    def test_validate_method_confirms_valid_manifests(self):
        atlas = make_test_atlas(num_frames=4)
        generator = ManifestGenerator()

        godot_m = generator.generate(atlas, format=ManifestFormat.GODOT_4)
        assert generator.validate(godot_m, format=ManifestFormat.GODOT_4) is True

        unity_m = generator.generate(atlas, format=ManifestFormat.UNITY_ATLAS)
        assert generator.validate(unity_m, format=ManifestFormat.UNITY_ATLAS) is True

        phaser_m = generator.generate(atlas, format=ManifestFormat.PHASER_ARRAY)
        assert generator.validate(phaser_m, format=ManifestFormat.PHASER_ARRAY) is True

        phaser_h = generator.generate(atlas, format=ManifestFormat.PHASER_HASH)
        assert generator.validate(phaser_h, format=ManifestFormat.PHASER_HASH) is True

        generic_m = generator.generate(atlas, format=ManifestFormat.GENERIC_JSON)
        assert generator.validate(generic_m, format=ManifestFormat.GENERIC_JSON) is True

    def test_validate_method_rejects_corrupted_manifest(self):
        generator = ManifestGenerator()
        corrupted = {"meta": {}}  # Missing required fields

        with pytest.raises(ManifestError):
            generator.validate(corrupted, format=ManifestFormat.GENERIC_JSON)


# ============================================================================
# 7. Edge Cases & Error Handling
# ============================================================================

class TestManifestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_atlas_raises_manifest_error(self):
        generator = ManifestGenerator()
        empty_atlas = SpriteAtlas(
            image=np.zeros((10, 10, 4), dtype=np.uint8),
            frames=[],
            layout=AtlasLayout.HORIZONTAL_STRIP,
            fps=12,
            size=(10, 10),
        )

        with pytest.raises(ManifestError):
            generator.generate(empty_atlas)

    def test_custom_frame_prefix(self):
        atlas = make_test_atlas(num_frames=2, frame_size=(20, 20))
        adapter = GenericManifestAdapter()
        manifest = adapter.generate(atlas, frame_prefix="fox_run_")

        assert manifest["frames"][0]["filename"] == "fox_run_000.png"
        assert manifest["frames"][1]["filename"] == "fox_run_001.png"

    def test_custom_pivot_applied(self):
        atlas = make_test_atlas(num_frames=2, frame_size=(20, 20))
        adapter = GenericManifestAdapter()
        manifest = adapter.generate(atlas, pivot=(0.5, 0.5))

        assert manifest["frames"][0]["pivot"] == {"x": 0.5, "y": 0.5}

    def test_individual_frames_layout_manifest(self):
        atlas = make_test_atlas(num_frames=3, layout=AtlasLayout.INDIVIDUAL_FRAMES)
        generator = ManifestGenerator()
        manifest = generator.generate(atlas, format=ManifestFormat.GENERIC_JSON)

        assert len(manifest["frames"]) == 3
        for f in manifest["frames"]:
            assert f["frame"]["x"] == 0
            assert f["frame"]["y"] == 0


# ============================================================================
# 8. AtlasPacker Manifest Integration Tests
# ============================================================================

class TestAtlasPackerManifestIntegration:
    """Tests verifying AtlasPacker seamlessly attaches and exports manifests."""

    def test_atlas_packer_pack_attaches_manifest(self):
        w, h = 32, 48
        frames = [
            Frame(
                index=i,
                image=np.full((h, w, 4), 200, dtype=np.uint8),
                duration_ms=83.33,
            )
            for i in range(4)
        ]
        packer = AtlasPacker()
        atlas = packer.pack(
            frames,
            layout=AtlasLayout.HORIZONTAL_STRIP,
            fps=12,
            manifest_format=ManifestFormat.GODOT_4,
            image_name="run_atlas.png",
            action=ActionType.RUN,
        )

        assert atlas.manifest is not None
        assert "animations" in atlas.manifest
        assert atlas.manifest["animations"][0]["name"] == "run"
        assert len(atlas.manifest["animations"][0]["frames"]) == 4

    def test_atlas_packer_export_manifest(self, tmp_path):
        w, h = 32, 48
        frames = [
            Frame(
                index=i,
                image=np.full((h, w, 4), 150, dtype=np.uint8),
                duration_ms=50.0,
            )
            for i in range(4)
        ]
        packer = AtlasPacker()
        atlas = packer.pack(frames, layout=AtlasLayout.GRID_MATRIX, fps=20)
        out_json = tmp_path / "custom" / "phaser_atlas.json"

        saved_path = packer.export_manifest(
            atlas=atlas,
            output_path=out_json,
            format=ManifestFormat.PHASER_ARRAY,
            image_name="grid_atlas.png",
            action="walk",
        )

        assert saved_path == out_json
        assert out_json.exists()

        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert isinstance(data["frames"], list)
        assert len(data["frames"]) == 4
        assert data["meta"]["image"] == "grid_atlas.png"


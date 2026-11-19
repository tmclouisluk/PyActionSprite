"""Unit tests for PyActionSprite domain models, enums, exceptions, and configuration."""

import math
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from py_action_sprite.domain.enums import (
    ActionType,
    AnchorMode,
    AtlasLayout,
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


# ============================================================================
# 1. Enums Tests
# ============================================================================

class TestActionTypeEnum:
    """Tests for ActionType enumeration."""

    def test_all_action_types_exist(self):
        expected_actions = {"run", "jump", "walk", "idle", "attack", "hurt", "dash"}
        actual_actions = {action.value for action in ActionType}
        assert expected_actions == actual_actions

    def test_action_type_members(self):
        assert ActionType.RUN.value == "run"
        assert ActionType.JUMP.value == "jump"
        assert ActionType.WALK.value == "walk"
        assert ActionType.IDLE.value == "idle"
        assert ActionType.ATTACK.value == "attack"
        assert ActionType.HURT.value == "hurt"
        assert ActionType.DASH.value == "dash"

    def test_from_str_case_insensitive(self):
        assert ActionType.from_str("RUN") == ActionType.RUN
        assert ActionType.from_str("run") == ActionType.RUN
        assert ActionType.from_str("Jump") == ActionType.JUMP

    def test_from_str_invalid_raises_value_error(self):
        with pytest.raises(ValueError):
            ActionType.from_str("fly")


class TestAtlasLayoutEnum:
    """Tests for AtlasLayout enumeration (Feature 6.3)."""

    def test_all_atlas_layouts_exist(self):
        expected_layouts = {
            "horizontal_strip",
            "grid",
            "vertical_strip",
            "individual_frames",
        }
        actual_layouts = {layout.value for layout in AtlasLayout}
        assert expected_layouts == actual_layouts

    def test_atlas_layout_aliases(self):
        assert AtlasLayout.HORIZONTAL_STRIP.value == "horizontal_strip"
        assert AtlasLayout.GRID_MATRIX.value == "grid"
        assert AtlasLayout.VERTICAL_STRIP.value == "vertical_strip"
        assert AtlasLayout.INDIVIDUAL_FRAMES.value == "individual_frames"

    def test_from_str_supports_aliases(self):
        assert AtlasLayout.from_str("horizontal_strip") == AtlasLayout.HORIZONTAL_STRIP
        assert AtlasLayout.from_str("grid") == AtlasLayout.GRID_MATRIX
        assert AtlasLayout.from_str("grid_matrix") == AtlasLayout.GRID_MATRIX
        assert AtlasLayout.from_str("vertical_strip") == AtlasLayout.VERTICAL_STRIP
        assert AtlasLayout.from_str("individual_frames") == AtlasLayout.INDIVIDUAL_FRAMES

    def test_from_str_invalid_raises_value_error(self):
        with pytest.raises(ValueError):
            AtlasLayout.from_str("circular")


class TestAnchorModeEnum:
    """Tests for AnchorMode enumeration (Feature 6.1)."""

    def test_all_anchor_modes_exist(self):
        expected_modes = {"ground_baseline", "center_pivot", "custom_offset"}
        actual_modes = {mode.value for mode in AnchorMode}
        assert expected_modes == actual_modes

    def test_anchor_mode_members(self):
        assert AnchorMode.GROUND_BASELINE.value == "ground_baseline"
        assert AnchorMode.CENTER_PIVOT.value == "center_pivot"
        assert AnchorMode.CUSTOM_OFFSET.value == "custom_offset"

    def test_from_str_case_insensitive(self):
        assert AnchorMode.from_str("GROUND_BASELINE") == AnchorMode.GROUND_BASELINE
        assert AnchorMode.from_str("ground_baseline") == AnchorMode.GROUND_BASELINE
        assert AnchorMode.from_str("center_pivot") == AnchorMode.CENTER_PIVOT

    def test_from_str_invalid_raises_value_error(self):
        with pytest.raises(ValueError):
            AnchorMode.from_str("top_left")


class TestManifestFormatEnum:
    """Tests for ManifestFormat enumeration (Feature 6.4)."""

    def test_all_manifest_formats_exist(self):
        expected_formats = {
            "godot_4",
            "unity_atlas",
            "phaser_array",
            "phaser_hash",
            "generic_json",
        }
        actual_formats = {fmt.value for fmt in ManifestFormat}
        assert expected_formats == actual_formats

    def test_from_str_supports_engine_shorthands(self):
        assert ManifestFormat.from_str("godot") == ManifestFormat.GODOT_4
        assert ManifestFormat.from_str("godot_4") == ManifestFormat.GODOT_4
        assert ManifestFormat.from_str("unity") == ManifestFormat.UNITY_ATLAS
        assert ManifestFormat.from_str("unity_atlas") == ManifestFormat.UNITY_ATLAS
        assert ManifestFormat.from_str("phaser") == ManifestFormat.PHASER_ARRAY
        assert ManifestFormat.from_str("phaser_array") == ManifestFormat.PHASER_ARRAY
        assert ManifestFormat.from_str("phaser_hash") == ManifestFormat.PHASER_HASH
        assert ManifestFormat.from_str("generic") == ManifestFormat.GENERIC_JSON
        assert ManifestFormat.from_str("generic_json") == ManifestFormat.GENERIC_JSON

    def test_from_str_invalid_raises_value_error(self):
        with pytest.raises(ValueError):
            ManifestFormat.from_str("unreal")


class TestJointTypeEnum:
    """Tests for JointType enumeration."""

    def test_anatomical_joints_exist(self):
        expected_joints = {
            "root", "pelvis", "torso", "chest", "neck", "head",
            "left_shoulder", "left_elbow", "left_hand",
            "right_shoulder", "right_elbow", "right_hand",
            "left_hip", "left_knee", "left_foot",
            "right_hip", "right_knee", "right_foot",
        }
        actual_joints = {joint.value for joint in JointType}
        assert expected_joints.issubset(actual_joints)

    def test_from_str(self):
        assert JointType.from_str("head") == JointType.HEAD
        assert JointType.from_str("LEFT_FOOT") == JointType.LEFT_FOOT


# ============================================================================
# 2. Custom Exceptions Tests
# ============================================================================

class TestCustomExceptions:
    """Tests for domain error hierarchy."""

    def test_all_domain_exceptions_inherit_from_base(self):
        assert issubclass(RiggingError, PyActionSpriteError)
        assert issubclass(KinematicError, PyActionSpriteError)
        assert issubclass(AtlasPackError, PyActionSpriteError)
        assert issubclass(PyReBackBridgeError, PyActionSpriteError)
        assert issubclass(ConfigurationError, PyActionSpriteError)
        assert issubclass(ManifestError, PyActionSpriteError)

    def test_exception_catching_polymorphism(self):
        try:
            raise RiggingError("Joint detection failed")
        except PyActionSpriteError as exc:
            assert "Joint detection failed" in str(exc)

        try:
            raise AtlasPackError("Atlas packing overflow")
        except PyActionSpriteError as exc:
            assert "Atlas packing overflow" in str(exc)


# ============================================================================
# 3. SquashStretchConfig Tests (Feature 6.2)
# ============================================================================

class TestSquashStretchConfig:
    """Tests for volume-preserving secondary physics configuration."""

    def test_default_squash_stretch_config(self):
        config = SquashStretchConfig()
        assert config.enabled is True
        assert config.amplitude == 0.15
        assert config.phase_offset == 0.0
        assert config.volume_preservation is True

    def test_volume_preservation_calculation(self):
        config = SquashStretchConfig(volume_preservation=True)
        # Vertical stretch on jump launch: sy = 1.15
        sx, sy = config.compute_scale(sy=1.15)
        assert sy == 1.15
        assert math.isclose(sx * sy, 1.0, rel_tol=1e-5)
        assert round(sx, 4) == round(1.0 / 1.15, 4)

        # Ground impact cushion: sy = 0.85
        sx_impact, sy_impact = config.compute_scale(sy=0.85)
        assert sy_impact == 0.85
        assert math.isclose(sx_impact * sy_impact, 1.0, rel_tol=1e-5)

    def test_disabled_volume_preservation(self):
        config = SquashStretchConfig(volume_preservation=False)
        sx, sy = config.compute_scale(sy=1.15)
        assert sy == 1.15
        assert sx == 1.0  # sx does not compensate when volume preservation is disabled

    def test_validate_volume_helper(self):
        config = SquashStretchConfig()
        assert config.validate_volume(sx=1.0, sy=1.0) is True
        assert config.validate_volume(sx=1.25, sy=0.8) is True
        assert config.validate_volume(sx=1.5, sy=1.0) is False

    def test_invalid_negative_amplitude_raises_validation_error(self):
        with pytest.raises(ValidationError):
            SquashStretchConfig(amplitude=-0.1)


# ============================================================================
# 4. Rigging Domain Entities (Keypoint, Bone, RigModel)
# ============================================================================

class TestRiggingEntities:
    """Tests for Keypoint, Bone, and RigModel dataclasses/models."""

    def test_keypoint_creation_and_properties(self):
        kp = Keypoint(name="head", x=128.0, y=64.0, confidence=0.95)
        assert kp.name == "head"
        assert kp.x == 128.0
        assert kp.y == 64.0
        assert kp.confidence == 0.95
        assert kp.coords == (128.0, 64.0)

    def test_keypoint_distance_calculation(self):
        kp1 = Keypoint(name="p1", x=0.0, y=0.0)
        kp2 = Keypoint(name="p2", x=3.0, y=4.0)
        assert math.isclose(kp1.distance_to(kp2), 5.0)

    def test_keypoint_invalid_confidence_raises_validation_error(self):
        with pytest.raises(ValidationError):
            Keypoint(name="bad", x=0.0, y=0.0, confidence=1.5)
        with pytest.raises(ValidationError):
            Keypoint(name="bad", x=0.0, y=0.0, confidence=-0.1)

    def test_bone_creation_and_properties(self):
        bone = Bone(
            name="spine",
            parent_joint="pelvis",
            child_joint="torso",
            length=45.5,
            rotation=0.0,
        )
        assert bone.name == "spine"
        assert bone.parent_joint == "pelvis"
        assert bone.child_joint == "torso"
        assert bone.length == 45.5
        assert bone.rotation == 0.0

    def test_bone_negative_length_raises_validation_error(self):
        with pytest.raises(ValidationError):
            Bone(name="invalid", parent_joint="a", child_joint="b", length=-5.0)

    def test_rig_model_creation_and_lookups(self):
        kp_root = Keypoint(name="root", x=100.0, y=200.0)
        kp_head = Keypoint(name="head", x=100.0, y=50.0)
        bone = Bone(name="spine", parent_joint="root", child_joint="head", length=150.0)

        rig = RigModel(
            keypoints={"root": kp_root, "head": kp_head},
            bones=[bone],
            root_keypoint="root",
            character_bbox=(50, 20, 100, 220),
        )

        assert rig.get_keypoint("root") == kp_root
        assert rig.get_keypoint("head") == kp_head
        assert rig.get_keypoint("nonexistent") is None
        assert rig.get_bone("spine") == bone
        assert rig.get_bone("nonexistent") is None
        assert rig.has_mesh is False

    def test_rig_model_with_mesh_arrays(self):
        vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float32)
        triangles = np.array([[0, 1, 2]], dtype=np.int32)
        weights = np.array([[1.0], [1.0], [1.0]], dtype=np.float32)

        rig = RigModel(
            keypoints={"root": Keypoint(name="root", x=0.0, y=0.0)},
            bones=[],
            vertices=vertices,
            triangles=triangles,
            skinning_weights=weights,
        )

        assert rig.has_mesh is True
        assert rig.vertex_count == 3
        assert rig.triangle_count == 1


# ============================================================================
# 5. Frame & SpriteAtlas Models
# ============================================================================

class TestFrameAndAtlasModels:
    """Tests for Frame and SpriteAtlas data structures."""

    def test_frame_creation_with_numpy_image(self):
        rgba_img = np.zeros((128, 64, 4), dtype=np.uint8)
        rgba_img[:, :, 3] = 255  # fully opaque
        frame = Frame(
            index=0,
            image=rgba_img,
            bbox=(0, 0, 64, 128),
            anchor_offset=(0.0, 2.5),
            duration_ms=83.33,
        )

        assert frame.index == 0
        assert frame.width == 64
        assert frame.height == 128
        assert frame.size == (64, 128)
        assert frame.anchor_offset == (0.0, 2.5)
        assert frame.duration_ms == 83.33

        # Convert to PIL
        pil_img = frame.to_pil()
        assert isinstance(pil_img, Image.Image)
        assert pil_img.size == (64, 128)

    def test_frame_creation_with_pil_image(self):
        pil_img = Image.new("RGBA", (100, 200), (255, 0, 0, 255))
        frame = Frame(index=1, image=pil_img)

        assert frame.width == 100
        assert frame.height == 200
        assert frame.size == (100, 200)

        # Convert to numpy
        np_arr = frame.to_numpy()
        assert isinstance(np_arr, np.ndarray)
        assert np_arr.shape == (200, 100, 4)

    def test_frame_negative_index_raises_validation_error(self):
        with pytest.raises(ValidationError):
            Frame(index=-1, image=np.zeros((32, 32, 4), dtype=np.uint8))

    def test_frame_negative_duration_raises_validation_error(self):
        with pytest.raises(ValidationError):
            Frame(
                index=0,
                image=np.zeros((32, 32, 4), dtype=np.uint8),
                duration_ms=-10.0,
            )

    def test_sprite_atlas_creation(self):
        frame0 = Frame(index=0, image=np.zeros((64, 64, 4), dtype=np.uint8))
        frame1 = Frame(index=1, image=np.zeros((64, 64, 4), dtype=np.uint8))
        atlas_img = np.zeros((64, 128, 4), dtype=np.uint8)

        atlas = SpriteAtlas(
            image=atlas_img,
            frames=[frame0, frame1],
            layout=AtlasLayout.HORIZONTAL_STRIP,
            fps=12,
            size=(128, 64),
            manifest={"meta": {"app": "PyActionSprite"}},
        )

        assert atlas.total_frames == 2
        assert atlas.fps == 12
        assert atlas.layout == AtlasLayout.HORIZONTAL_STRIP
        assert atlas.size == (128, 64)
        assert atlas.width == 128
        assert atlas.height == 64
        assert len(atlas.frames) == 2
        assert atlas.manifest is not None
        assert atlas.manifest["meta"]["app"] == "PyActionSprite"


class TestPoseTransformAndPipelineResult:
    """Tests for PoseTransform and PipelineResult models."""

    def test_pose_transform_creation(self):
        pose = PoseTransform(
            phase=0.5,
            joint_rotations={"left_hip": 25.0, "right_hip": -25.0},
            root_offset=(0.0, 4.0),
            scale=(0.95, 1.05),
        )
        assert pose.phase == 0.5
        assert pose.joint_rotations["left_hip"] == 25.0
        assert pose.root_offset == (0.0, 4.0)
        assert pose.scale == (0.95, 1.05)

    def test_pose_transform_invalid_phase_raises_validation_error(self):
        with pytest.raises(ValidationError):
            PoseTransform(phase=1.5)
        with pytest.raises(ValidationError):
            PoseTransform(phase=-0.1)

    def test_pipeline_result_creation(self):
        result = PipelineResult(
            atlas_path=Path("output/atlas.png"),
            manifest_path=Path("output/manifest.json"),
            gif_path=Path("output/preview.gif"),
        )
        assert result.atlas_path == Path("output/atlas.png")
        assert result.manifest_path == Path("output/manifest.json")
        assert result.gif_path == Path("output/preview.gif")
        assert result.frames == []


# ============================================================================
# 6. PipelineConfig Validation Tests
# ============================================================================

class TestPipelineConfig:
    """Tests for PipelineConfig model and parameter validations."""

    def test_default_pipeline_config(self):
        config = PipelineConfig()
        assert config.action == ActionType.RUN
        assert config.number_of_frames == 8
        assert config.output_path is None
        assert config.layout == AtlasLayout.HORIZONTAL_STRIP
        assert config.manifest_format == ManifestFormat.GENERIC_JSON
        assert config.fps == 12
        assert config.frame_size is None
        assert config.ground_alignment is True
        assert config.anchor_mode == AnchorMode.GROUND_BASELINE
        assert config.squash_stretch is True
        assert isinstance(config.squash_stretch_config, SquashStretchConfig)
        assert config.margin == 10
        assert config.engine == "procedural"
        assert config.export_frames is False
        assert config.export_gif is True
        assert config.export_json is True

    def test_valid_custom_pipeline_config(self):
        config = PipelineConfig(
            action=ActionType.JUMP,
            number_of_frames=6,
            layout=AtlasLayout.GRID_MATRIX,
            manifest_format=ManifestFormat.GODOT_4,
            fps=24,
            frame_size=(256, 256),
            ground_alignment=False,
            margin=5,
            engine="neural_tps",
            export_frames=True,
        )
        assert config.action == ActionType.JUMP
        assert config.number_of_frames == 6
        assert config.layout == AtlasLayout.GRID_MATRIX
        assert config.manifest_format == ManifestFormat.GODOT_4
        assert config.fps == 24
        assert config.frame_size == (256, 256)
        assert config.ground_alignment is False
        assert config.margin == 5
        assert config.engine == "neural_tps"
        assert config.export_frames is True

    def test_string_coercion_for_enums(self):
        config = PipelineConfig(
            action="jump",
            layout="grid",
            manifest_format="godot",
            anchor_mode="center_pivot",
        )
        assert config.action == ActionType.JUMP
        assert config.layout == AtlasLayout.GRID_MATRIX
        assert config.manifest_format == ManifestFormat.GODOT_4
        assert config.anchor_mode == AnchorMode.CENTER_PIVOT

    @pytest.mark.parametrize("frames", [2, 4, 8, 16, 32, 64])
    def test_valid_number_of_frames_range(self, frames):
        config = PipelineConfig(number_of_frames=frames)
        assert config.number_of_frames == frames

    @pytest.mark.parametrize("invalid_frames", [0, 1, -5, 65, 100])
    def test_invalid_number_of_frames_raises_validation_error(self, invalid_frames):
        with pytest.raises(ValidationError):
            PipelineConfig(number_of_frames=invalid_frames)

    @pytest.mark.parametrize("valid_fps", [1, 12, 24, 30, 60])
    def test_valid_fps_range(self, valid_fps):
        config = PipelineConfig(fps=valid_fps)
        assert config.fps == valid_fps

    @pytest.mark.parametrize("invalid_fps", [0, -1, 61, 120])
    def test_invalid_fps_raises_validation_error(self, invalid_fps):
        with pytest.raises(ValidationError):
            PipelineConfig(fps=invalid_fps)

    def test_negative_margin_raises_validation_error(self):
        with pytest.raises(ValidationError):
            PipelineConfig(margin=-1)

    @pytest.mark.parametrize(
        "invalid_frame_size",
        [(0, 100), (100, 0), (-10, 50), (50, -10), (0, 0)],
    )
    def test_non_positive_frame_size_raises_validation_error(self, invalid_frame_size):
        with pytest.raises(ValidationError):
            PipelineConfig(frame_size=invalid_frame_size)

    def test_invalid_engine_raises_validation_error(self):
        with pytest.raises(ValidationError):
            PipelineConfig(engine="quantum_diffusion")

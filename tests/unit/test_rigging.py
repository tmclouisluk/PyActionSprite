"""Unit tests for JointEstimator, SkinningWeights, and build_rig pipeline (Phase 3)."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import pytest

from py_action_sprite.domain.enums import JointType
from py_action_sprite.domain.exceptions import RiggingError
from py_action_sprite.domain.models import Bone, Keypoint, RigModel
from py_action_sprite.core.rigging.joint_detector import JointDetector, JointEstimator
from py_action_sprite.core.rigging.skinning import SkinningEngine, SkinningWeights
from py_action_sprite.core.rigging import build_rig


@pytest.fixture
def humanoid_silhouette() -> np.ndarray:
    """Generate a 400x500 RGBA image with a clear humanoid silhouette."""
    img = Image.new("RGBA", (400, 500), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Head (circle at 200, 80, r=35)
    draw.ellipse([165, 45, 235, 115], fill=(220, 220, 220, 255))
    # Neck & Torso (rect from 160, 115 to 240, 280)
    draw.rectangle([160, 115, 240, 280], fill=(220, 220, 220, 255))
    # Left Arm (110, 130 to 160, 270)
    draw.rectangle([110, 130, 160, 270], fill=(220, 220, 220, 255))
    # Right Arm (240, 130 to 290, 270)
    draw.rectangle([240, 130, 290, 270], fill=(220, 220, 220, 255))
    # Left Leg (140, 280 to 190, 450)
    draw.rectangle([140, 280, 190, 450], fill=(220, 220, 220, 255))
    # Right Leg (210, 280 to 260, 450)
    draw.rectangle([210, 280, 260, 450], fill=(220, 220, 220, 255))

    return np.array(img)


@pytest.fixture
def fox_image_path() -> Path:
    """Path to the benchmark fox_after.png character."""
    path = Path("examples/fox_after.png")
    assert path.exists(), f"Benchmark asset not found at {path}"
    return path


class TestJointEstimator:
    """Tests for anatomical joint detection and bone construction."""

    def test_joint_estimator_alias(self):
        assert JointDetector is JointEstimator

    def test_estimate_joints_on_humanoid_silhouette(self, humanoid_silhouette):
        estimator = JointEstimator()
        keypoints = estimator.estimate_joints(humanoid_silhouette)

        assert isinstance(keypoints, dict)
        # Verify core anatomical keypoints exist
        expected_joints = [
            "root",
            "pelvis",
            "torso",
            "chest",
            "neck",
            "head",
            "left_shoulder",
            "left_elbow",
            "left_hand",
            "right_shoulder",
            "right_elbow",
            "right_hand",
            "left_hip",
            "left_knee",
            "left_foot",
            "right_hip",
            "right_knee",
            "right_foot",
        ]
        for joint in expected_joints:
            assert joint in keypoints, f"Missing keypoint: {joint}"
            kp = keypoints[joint]
            assert isinstance(kp, Keypoint)
            assert 0 <= kp.x < humanoid_silhouette.shape[1]
            assert 0 <= kp.y < humanoid_silhouette.shape[0]

        # Anatomical vertical ordering assertions
        # Head above neck, neck above chest/torso, chest above pelvis, pelvis above knees, knees above feet
        assert keypoints["head"].y < keypoints["neck"].y
        assert keypoints["neck"].y < keypoints["torso"].y
        assert keypoints["torso"].y < keypoints["pelvis"].y
        assert keypoints["pelvis"].y < keypoints["left_knee"].y
        assert keypoints["pelvis"].y < keypoints["right_knee"].y
        assert keypoints["left_knee"].y < keypoints["left_foot"].y
        assert keypoints["right_knee"].y < keypoints["right_foot"].y

        # Left / Right horizontal ordering assertions
        assert keypoints["left_shoulder"].x < keypoints["right_shoulder"].x
        assert keypoints["left_hip"].x < keypoints["right_hip"].x

    def test_estimate_joints_on_fox_benchmark(self, fox_image_path):
        img = Image.open(fox_image_path)
        estimator = JointEstimator()
        keypoints = estimator.estimate_joints(img)

        assert "head" in keypoints
        assert "pelvis" in keypoints
        assert "root" in keypoints
        assert "left_foot" in keypoints
        assert "right_foot" in keypoints

        # Character is within bounding box (50, 140, 350, 460)
        for name, kp in keypoints.items():
            assert 40 <= kp.x <= 360, f"Keypoint {name} x={kp.x} out of character bounds"
            assert 130 <= kp.y <= 470, f"Keypoint {name} y={kp.y} out of character bounds"

    def test_build_bones_creates_valid_hierarchy(self, humanoid_silhouette):
        estimator = JointEstimator()
        keypoints = estimator.estimate_joints(humanoid_silhouette)
        bones = estimator.build_bones(keypoints)

        assert isinstance(bones, list)
        assert len(bones) >= 8  # Spine, neck, head, 2 arms (2 bones each), 2 legs (2 bones each)

        bone_names = [b.name for b in bones]
        assert any("spine" in b.lower() or "torso" in b.lower() for b in bone_names)
        assert any("head" in b.lower() or "neck" in b.lower() for b in bone_names)

        for bone in bones:
            assert isinstance(bone, Bone)
            assert bone.parent_joint in keypoints
            assert bone.child_joint in keypoints
            assert bone.length > 0.0
            # Length should match Euclidean distance between keypoints
            parent_kp = keypoints[bone.parent_joint]
            child_kp = keypoints[bone.child_joint]
            expected_len = parent_kp.distance_to(child_kp)
            assert pytest.approx(bone.length, rel=1e-3) == expected_len

    def test_estimate_joints_empty_image_raises_rigging_error(self):
        empty_img = np.zeros((100, 100, 4), dtype=np.uint8)
        estimator = JointEstimator()
        with pytest.raises(RiggingError, match="Cannot estimate joints from empty silhouette"):
            estimator.estimate_joints(empty_img)


class TestSkinningWeights:
    """Tests for Linear Blend Skinning (LBS) weight computation."""

    def test_skinning_weights_alias(self):
        assert SkinningEngine is SkinningWeights

    def test_compute_skinning_weights_partition_of_unity(self):
        # Create a simple vertical bone from (50, 0) to (50, 100) and another from (50, 100) to (50, 200)
        kp_root = Keypoint(name="root", x=50.0, y=0.0)
        kp_mid = Keypoint(name="mid", x=50.0, y=100.0)
        kp_end = Keypoint(name="end", x=50.0, y=200.0)
        keypoints = {"root": kp_root, "mid": kp_mid, "end": kp_end}

        bone1 = Bone(name="b1", parent_joint="root", child_joint="mid", length=100.0)
        bone2 = Bone(name="b2", parent_joint="mid", child_joint="end", length=100.0)
        bones = [bone1, bone2]

        # Vertices along the line and around it
        vertices = np.array([
            [50.0, 20.0],   # Close to bone 1
            [50.0, 50.0],   # Center of bone 1
            [50.0, 100.0],  # Joint between bone 1 and 2
            [50.0, 150.0],  # Center of bone 2
            [50.0, 180.0],  # Close to end of bone 2
            [30.0, 50.0],   # Offset left near bone 1
            [70.0, 150.0],  # Offset right near bone 2
        ], dtype=np.float32)

        skinning = SkinningWeights(falloff_power=2.0)
        weights = skinning.compute_weights(vertices, bones, keypoints)

        assert isinstance(weights, np.ndarray)
        assert weights.shape == (len(vertices), len(bones))
        assert weights.dtype == np.float32

        # Non-negative weights
        assert np.all(weights >= 0.0)

        # Partition of unity: sum of weights across bones for each vertex must be 1.0
        row_sums = np.sum(weights, axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)

        # Proximity assertions: vertex 1 (close to b1) should have weight[0] >> weight[1]
        assert weights[1, 0] > weights[1, 1]
        assert weights[1, 0] > 0.8

        # Vertex 3 (close to b2) should have weight[1] >> weight[0]
        assert weights[3, 1] > weights[3, 0]
        assert weights[3, 1] > 0.8

        # Vertex at joint (50, 100) should be shared evenly
        assert pytest.approx(weights[2, 0], abs=0.1) == 0.5
        assert pytest.approx(weights[2, 1], abs=0.1) == 0.5

    def test_compute_skinning_weights_with_max_influences(self):
        # 5 bones
        keypoints = {f"p{i}": Keypoint(name=f"p{i}", x=float(i * 20), y=50.0) for i in range(6)}
        bones = [
            Bone(name=f"b{i}", parent_joint=f"p{i}", child_joint=f"p{i+1}", length=20.0)
            for i in range(5)
        ]
        vertices = np.array([[50.0, 50.0], [10.0, 50.0]], dtype=np.float32)

        skinning = SkinningWeights(max_influences=2)
        weights = skinning.compute_weights(vertices, bones, keypoints)

        assert weights.shape == (2, 5)
        # At most 2 non-zero weights per vertex
        for row in weights:
            assert np.count_nonzero(row > 1e-4) <= 2
            assert pytest.approx(np.sum(row), abs=1e-5) == 1.0

    def test_compute_skinning_weights_empty_raises_rigging_error(self):
        skinning = SkinningWeights()
        with pytest.raises(RiggingError, match="Vertices array cannot be empty"):
            skinning.compute_weights(np.zeros((0, 2), dtype=np.float32), [], {})

    def test_compute_skinning_weights_empty_bones_raises_rigging_error(self):
        skinning = SkinningWeights()
        with pytest.raises(RiggingError, match="Bones list cannot be empty"):
            skinning.compute_weights(np.array([[10.0, 10.0]], dtype=np.float32), [], {})

    def test_compute_skinning_weights_missing_keypoint_raises_rigging_error(self):
        skinning = SkinningWeights()
        bone = Bone(name="bad_bone", parent_joint="p1", child_joint="nonexistent", length=10.0)
        kp = Keypoint(name="p1", x=0.0, y=0.0)
        with pytest.raises(RiggingError, match="Bone 'bad_bone' references missing keypoints"):
            skinning.compute_weights(np.array([[5.0, 5.0]], dtype=np.float32), [bone], {"p1": kp})

    def test_compute_skinning_weights_degenerate_zero_length_bone(self):
        kp1 = Keypoint(name="p1", x=10.0, y=10.0)
        bone = Bone(name="point_bone", parent_joint="p1", child_joint="p1", length=0.0)
        vertices = np.array([[10.0, 10.0], [20.0, 10.0]], dtype=np.float32)

        skinning = SkinningWeights()
        weights = skinning.compute_weights(vertices, [bone], {"p1": kp1})
        assert weights.shape == (2, 1)
        np.testing.assert_allclose(weights, 1.0, atol=1e-5)


class TestBuildRigPipeline:
    """Tests for the high-level build_rig integration."""

    def test_build_rig_on_fox_benchmark(self, fox_image_path):
        rig = build_rig(fox_image_path)

        assert isinstance(rig, RigModel)
        assert rig.has_mesh is True
        assert rig.vertex_count > 20
        assert rig.triangle_count > 20
        assert len(rig.keypoints) >= 10
        assert len(rig.bones) >= 8
        assert rig.skinning_weights is not None
        assert rig.skinning_weights.shape == (rig.vertex_count, len(rig.bones))
        assert rig.character_bbox is not None
        assert rig.root_keypoint in rig.keypoints

        # Verify skinning weights satisfy partition of unity
        row_sums = np.sum(rig.skinning_weights, axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)

    def test_build_rig_on_humanoid_silhouette(self, humanoid_silhouette):
        rig = build_rig(humanoid_silhouette)

        assert isinstance(rig, RigModel)
        assert rig.has_mesh is True
        assert rig.vertex_count > 0
        assert rig.triangle_count > 0
        assert rig.get_keypoint("head") is not None
        assert rig.get_keypoint("pelvis") is not None
        assert rig.get_keypoint("root") is not None

    def test_build_rig_with_pil_image_and_custom_params(self, humanoid_silhouette):
        pil_img = Image.fromarray(humanoid_silhouette)
        rig = build_rig(
            pil_img,
            grid_step=30,
            epsilon_factor=0.01,
            falloff_power=3.0,
            max_influences=2,
        )
        assert isinstance(rig, RigModel)
        assert rig.has_mesh is True
        assert rig.skinning_weights.shape == (rig.vertex_count, len(rig.bones))
        for row in rig.skinning_weights:
            assert np.count_nonzero(row > 1e-4) <= 2

    def test_build_rig_invalid_image_raises_rigging_error(self):
        empty_img = np.zeros((100, 100, 4), dtype=np.uint8)
        with pytest.raises(RiggingError):
            build_rig(empty_img)

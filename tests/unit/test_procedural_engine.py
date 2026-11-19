"""Unit tests for Phase 5: Procedural Mesh Deformation & Rendering Engine."""

import math
from pathlib import Path
from typing import List
import numpy as np
import pytest
from PIL import Image, ImageDraw

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.exceptions import KinematicError, RiggingError
from py_action_sprite.domain.models import Frame, Keypoint, PoseTransform, RigModel, SquashStretchConfig
from py_action_sprite.core.actions.base import BaseKinematicAction
from py_action_sprite.core.actions.run import RunCycleAction
from py_action_sprite.core.actions.jump import JumpAction
from py_action_sprite.core.actions.walk import WalkCycleAction
from py_action_sprite.core.actions.idle import IdleAction
from py_action_sprite.core.actions.squash_stretch import SquashStretchEngine
from py_action_sprite.core.rigging import build_rig
from py_action_sprite.core.engines.base import IAnimationEngine
from py_action_sprite.core.engines.procedural import (
    ContinuousPhaseSampler,
    ForwardKinematics,
    ProceduralMeshEngine,
    ProceduralMeshRenderer,
)


@pytest.fixture
def fox_image_path() -> Path:
    """Path to the benchmark fox_after.png character."""
    path = Path("examples/fox_after.png")
    assert path.exists(), f"Benchmark asset not found at {path}"
    return path


@pytest.fixture
def fox_rig(fox_image_path: Path) -> RigModel:
    """Pre-built RigModel for benchmark fox character."""
    return build_rig(fox_image_path)


@pytest.fixture
def synthetic_character() -> np.ndarray:
    """Generate a simple 200x200 RGBA image with a colored character silhouette."""
    img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Head
    draw.ellipse([80, 20, 120, 60], fill=(220, 50, 50, 255))
    # Body
    draw.rectangle([75, 60, 125, 140], fill=(50, 180, 50, 255))
    # Left Leg
    draw.rectangle([75, 140, 95, 190], fill=(50, 50, 220, 255))
    # Right Leg
    draw.rectangle([105, 140, 125, 190], fill=(50, 50, 220, 255))
    return np.array(img)


@pytest.fixture
def synthetic_rig(synthetic_character: np.ndarray) -> RigModel:
    """Pre-built RigModel for synthetic character."""
    return build_rig(synthetic_character, grid_step=15)


class TestContinuousPhaseSampler:
    """Tests for ContinuousPhaseSampler and loop boundary guarantees."""

    def test_sampler_uniform_phases(self):
        sampler = ContinuousPhaseSampler()
        phases = sampler.sample_phases(number_of_frames=8, is_looping=True)

        assert len(phases) == 8
        expected = np.array([0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875], dtype=np.float32)
        np.testing.assert_allclose(phases, expected, atol=1e-5)

    def test_sampler_endpoint_phases(self):
        sampler = ContinuousPhaseSampler()
        phases = sampler.sample_phases(number_of_frames=5, endpoint=True)

        assert len(phases) == 5
        expected = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
        np.testing.assert_allclose(phases, expected, atol=1e-5)

    def test_sampler_invalid_frame_counts(self):
        sampler = ContinuousPhaseSampler()
        with pytest.raises(KinematicError, match="must be >= 2"):
            sampler.sample_phases(1)
        with pytest.raises(KinematicError, match="must be >= 2"):
            sampler.sample_phases(0)

    @pytest.mark.parametrize("action_cls", [RunCycleAction, WalkCycleAction, IdleAction])
    def test_cyclic_actions_loop_boundary_continuity(self, action_cls):
        """Verify seamless loop boundary guarantee: pose(t=0) == pose(t=1) for cyclic actions."""
        sampler = ContinuousPhaseSampler()
        action = action_cls()
        assert action.is_looping is True

        is_continuous = sampler.verify_loop_continuity(action, tolerance=1e-3)
        assert is_continuous is True

        pose_0 = action.get_pose(0.0)
        pose_1 = action.get_pose(1.0)
        assert pytest.approx(pose_0.root_offset, abs=1e-3) == pose_1.root_offset
        for joint, angle in pose_0.joint_rotations.items():
            assert pytest.approx(angle, abs=1e-2) == pose_1.joint_rotations[joint]

    def test_sample_trajectory_with_squash(self):
        sampler = ContinuousPhaseSampler()
        action = JumpAction()
        squash = SquashStretchEngine(SquashStretchConfig(enabled=True, amplitude=0.15))

        trajectory = sampler.sample_trajectory(action, number_of_frames=6, squash_engine=squash)
        assert len(trajectory) == 6
        assert all(isinstance(p, PoseTransform) for p in trajectory)
        # Verify squash & stretch scale was applied (not all 1.0)
        scales = [p.scale for p in trajectory]
        assert any(s != (1.0, 1.0) for s in scales)


class TestForwardKinematics:
    """Tests for Forward Kinematics evaluation and bone transformation."""

    def test_neutral_pose_identity_transform(self, fox_rig):
        fk = ForwardKinematics()
        neutral_pose = PoseTransform(phase=0.0, joint_rotations={}, root_offset=(0.0, 0.0), scale=(1.0, 1.0))

        posed_keypoints, bone_transforms = fk.evaluate(fox_rig, neutral_pose)

        assert len(posed_keypoints) > 0
        # Root keypoint should remain at rest position
        root_rest = fox_rig.keypoints[fox_rig.root_keypoint]
        root_posed = posed_keypoints[fox_rig.root_keypoint]
        assert pytest.approx(root_posed[0], abs=1e-4) == root_rest.x
        assert pytest.approx(root_posed[1], abs=1e-4) == root_rest.y

        # All bone transforms should have identity rotation
        for b_idx, (R, t) in enumerate(bone_transforms):
            np.testing.assert_allclose(R, np.eye(2), atol=1e-4)

    def test_root_translation_propagates_to_all_joints(self, fox_rig):
        fk = ForwardKinematics()
        dx, dy = 15.0, -25.0
        pose = PoseTransform(phase=0.0, joint_rotations={}, root_offset=(dx, dy), scale=(1.0, 1.0))

        posed_keypoints, _ = fk.evaluate(fox_rig, pose)

        for name, rest_kp in fox_rig.keypoints.items():
            if name in posed_keypoints:
                posed_pt = posed_keypoints[name]
                assert pytest.approx(posed_pt[0], abs=1e-3) == rest_kp.x + dx
                assert pytest.approx(posed_pt[1], abs=1e-3) == rest_kp.y + dy

    def test_bone_length_conservation(self, fox_rig):
        """Bone lengths must be strictly conserved under joint rotation."""
        fk = ForwardKinematics()
        # Rotate joints arbitrarily
        rotations = {
            "root": 5.0,
            "torso": 15.0,
            "left_shoulder": -30.0,
            "left_elbow": 45.0,
            "left_hip": 40.0,
            "left_knee": -35.0,
        }
        pose = PoseTransform(phase=0.5, joint_rotations=rotations, root_offset=(10.0, 10.0), scale=(1.0, 1.0))

        posed_keypoints, _ = fk.evaluate(fox_rig, pose)

        for bone in fox_rig.bones:
            if bone.parent_joint in posed_keypoints and bone.child_joint in posed_keypoints:
                p_pos = posed_keypoints[bone.parent_joint]
                c_pos = posed_keypoints[bone.child_joint]
                posed_len = math.hypot(c_pos[0] - p_pos[0], c_pos[1] - p_pos[1])
                assert pytest.approx(posed_len, rel=1e-3) == bone.length

    def test_hierarchical_limb_rotation(self, synthetic_rig):
        fk = ForwardKinematics()
        # Rest pose
        neutral = PoseTransform(phase=0.0, joint_rotations={}, root_offset=(0.0, 0.0), scale=(1.0, 1.0))
        kps_neutral, _ = fk.evaluate(synthetic_rig, neutral)

        # Rotate left thigh by 45 degrees
        pose_rotated = PoseTransform(
            phase=0.0,
            joint_rotations={"left_hip": 45.0},
            root_offset=(0.0, 0.0),
            scale=(1.0, 1.0),
        )
        kps_rotated, _ = fk.evaluate(synthetic_rig, pose_rotated)

        # Left hip should remain at rest position
        assert pytest.approx(kps_neutral["left_hip"], abs=1e-4) == kps_rotated["left_hip"]
        # Left knee and foot must move
        assert not np.allclose(kps_neutral["left_knee"], kps_rotated["left_knee"])
        assert not np.allclose(kps_neutral["left_foot"], kps_rotated["left_foot"])


class TestMeshDeformationLBS:
    """Tests for Linear Blend Skinning (LBS) 2D vertex deformation."""

    def test_neutral_pose_vertices_unchanged(self, fox_rig):
        engine = ProceduralMeshEngine()
        neutral = PoseTransform(phase=0.0, joint_rotations={}, root_offset=(0.0, 0.0), scale=(1.0, 1.0))

        deformed_v = engine.deform_mesh(fox_rig, neutral)

        assert deformed_v.shape == fox_rig.vertices.shape
        np.testing.assert_allclose(deformed_v, fox_rig.vertices, atol=1e-3)

    def test_mesh_translation_matches_root_offset(self, fox_rig):
        engine = ProceduralMeshEngine()
        dx, dy = 12.0, -8.0
        pose = PoseTransform(phase=0.0, joint_rotations={}, root_offset=(dx, dy), scale=(1.0, 1.0))

        deformed_v = engine.deform_mesh(fox_rig, pose)

        expected_v = fox_rig.vertices + np.array([dx, dy], dtype=np.float32)
        np.testing.assert_allclose(deformed_v, expected_v, atol=1e-3)

    def test_vertex_count_preservation(self, fox_rig):
        engine = ProceduralMeshEngine()
        pose = RunCycleAction().get_pose(0.25)

        deformed_v = engine.deform_mesh(fox_rig, pose)
        assert len(deformed_v) == len(fox_rig.vertices)

    def test_smoothness_across_run_trajectory(self, fox_rig):
        """Consecutive animation frames should have smooth, continuous vertex movements."""
        engine = ProceduralMeshEngine()
        action = RunCycleAction()
        trajectory = action.get_trajectory(number_of_frames=8)

        deformations = [engine.deform_mesh(fox_rig, pose) for pose in trajectory]

        max_displacements = []
        for i in range(len(deformations) - 1):
            disp = np.linalg.norm(deformations[i + 1] - deformations[i], axis=1)
            max_displacements.append(np.max(disp))

        # Check loop step from frame 7 back to frame 0
        loop_disp = np.linalg.norm(deformations[0] - deformations[-1], axis=1)
        max_displacements.append(np.max(loop_disp))

        # All frame-to-frame vertex displacements should be continuous and bounded
        for d in max_displacements:
            assert d < 90.0, f"Displacement {d:.2f}px between frames exceeds threshold"

    def test_unmeshed_rig_raises_error(self):
        engine = ProceduralMeshEngine()
        unmeshed_rig = RigModel(keypoints={}, bones=[], vertices=None, triangles=None)
        pose = PoseTransform(phase=0.0)

        with pytest.raises(RiggingError, match="does not contain a valid triangular mesh"):
            engine.deform_mesh(unmeshed_rig, pose)


class TestProceduralMeshRenderer:
    """Tests for ProceduralMeshRenderer frame and animation rendering."""

    def test_protocol_and_inheritance(self):
        engine = ProceduralMeshEngine()
        assert isinstance(engine, IAnimationEngine)
        assert engine.name == "procedural"
        # Verify alias
        assert ProceduralMeshRenderer is ProceduralMeshEngine

    def test_render_single_frame_dimensions_and_alpha(self, synthetic_character, synthetic_rig):
        renderer = ProceduralMeshRenderer()
        pose = RunCycleAction().get_pose(0.25)

        frame = renderer.render_frame(
            image=synthetic_character,
            rig=synthetic_rig,
            pose=pose,
            frame_index=0,
            duration_ms=83.33,
        )

        assert isinstance(frame, Frame)
        assert frame.index == 0
        assert frame.duration_ms == 83.33
        assert frame.width == synthetic_character.shape[1]
        assert frame.height == synthetic_character.shape[0]

        frame_np = frame.to_numpy()
        assert frame_np.shape == (200, 200, 4)
        # Ensure rendered frame contains non-empty alpha
        alpha_count = np.count_nonzero(frame_np[:, :, 3] > 10)
        assert alpha_count > 500

    def test_custom_canvas_size(self, synthetic_character, synthetic_rig):
        renderer = ProceduralMeshRenderer()
        pose = PoseTransform(phase=0.0)

        target_size = (300, 250)
        frame = renderer.render_frame(
            image=synthetic_character,
            rig=synthetic_rig,
            pose=pose,
            canvas_size=target_size,
        )

        assert frame.size == target_size
        frame_np = frame.to_numpy()
        assert frame_np.shape == (250, 300, 4)

    def test_render_animation_frame_count(self, synthetic_character, synthetic_rig):
        engine = ProceduralMeshEngine()
        frames = engine.render_animation(
            image=synthetic_character,
            action=ActionType.RUN,
            number_of_frames=8,
            rig=synthetic_rig,
            fps=12,
        )

        assert isinstance(frames, list)
        assert len(frames) == 8
        for i, frame in enumerate(frames):
            assert isinstance(frame, Frame)
            assert frame.index == i
            assert frame.timestamp == pytest.approx(i * (1000.0 / 12) / 1000.0, abs=1e-3)
            assert frame.duration_ms == pytest.approx(1000.0 / 12, abs=1e-2)

    def test_benchmark_fox_run_8_frames(self, fox_image_path, fox_rig):
        """Benchmark test: Render 8-frame Run Cycle on reference fox_after.png."""
        engine = ProceduralMeshEngine()
        frames = engine.render_animation(
            image=fox_image_path,
            action=ActionType.RUN,
            number_of_frames=8,
            rig=fox_rig,
            fps=12,
        )

        assert len(frames) == 8
        for frame in frames:
            assert frame.width == 400
            assert frame.height == 600
            img_np = frame.to_numpy()
            alpha_pixels = np.count_nonzero(img_np[:, :, 3] > 10)
            # Reference fox has ~50,000 opaque pixels
            assert alpha_pixels > 30000

    def test_benchmark_fox_jump_6_frames_with_squash(self, fox_image_path, fox_rig):
        """Benchmark test: Render 6-frame Jump on reference fox with Squash & Stretch."""
        engine = ProceduralMeshEngine()
        frames = engine.render_animation(
            image=fox_image_path,
            action=ActionType.JUMP,
            number_of_frames=6,
            rig=fox_rig,
            squash_stretch=True,
            fps=10,
        )

        assert len(frames) == 6
        # Compare anticipation (squashed) vs apex (stretched/elevated)
        frame_anticipation = frames[0].to_numpy()
        frame_apex = frames[3].to_numpy()

        # Both frames should have foreground content
        assert np.count_nonzero(frame_anticipation[:, :, 3] > 10) > 30000
        assert np.count_nonzero(frame_apex[:, :, 3] > 10) > 30000

        # Pixel contents must be measurably different due to kinematics
        mse = np.mean((frame_anticipation.astype(float) - frame_apex.astype(float)) ** 2)
        assert mse > 50.0

    def test_render_animation_auto_rig_generation(self, synthetic_character):
        """Engine should automatically build rig if not pre-supplied."""
        engine = ProceduralMeshEngine()
        frames = engine.render_animation(
            image=synthetic_character,
            action=ActionType.IDLE,
            number_of_frames=4,
            rig=None,
        )

        assert len(frames) == 4
        assert all(f.to_numpy().shape == (200, 200, 4) for f in frames)

    def test_render_modes_remap_and_affine(self, synthetic_character, synthetic_rig):
        """Test both affine and remap rendering modes produce non-empty valid frames."""
        pose = RunCycleAction().get_pose(0.25)

        engine_affine = ProceduralMeshEngine(render_mode="affine")
        frame_affine = engine_affine.render_frame(synthetic_character, synthetic_rig, pose)

        engine_remap = ProceduralMeshEngine(render_mode="remap")
        frame_remap = engine_remap.render_frame(synthetic_character, synthetic_rig, pose)

        assert frame_affine.size == (200, 200)
        assert frame_remap.size == (200, 200)

        alpha_affine = np.count_nonzero(frame_affine.to_numpy()[:, :, 3] > 10)
        alpha_remap = np.count_nonzero(frame_remap.to_numpy()[:, :, 3] > 10)
        assert alpha_affine > 500
        assert alpha_remap > 500

    def test_render_frame_from_pil_image(self, synthetic_character, synthetic_rig):
        renderer = ProceduralMeshRenderer()
        pil_img = Image.fromarray(synthetic_character)
        pose = PoseTransform(phase=0.0)

        frame = renderer.render_frame(pil_img, synthetic_rig, pose)
        assert frame.width == 200
        assert frame.height == 200

    def test_render_invalid_action_raises_error(self, synthetic_character, synthetic_rig):
        engine = ProceduralMeshEngine()
        with pytest.raises(Exception):
            engine.render_animation(
                image=synthetic_character,
                action="invalid_unknown_action",
                number_of_frames=4,
                rig=synthetic_rig,
            )

    def test_render_invalid_frame_count_raises_error(self, synthetic_character, synthetic_rig):
        engine = ProceduralMeshEngine()
        with pytest.raises(KinematicError, match="must be >= 2"):
            engine.render_animation(
                image=synthetic_character,
                action=ActionType.RUN,
                number_of_frames=1,
                rig=synthetic_rig,
            )

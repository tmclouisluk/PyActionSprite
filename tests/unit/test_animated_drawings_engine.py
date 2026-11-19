"""Unit tests for Meta Animated Drawings Headless Engine (Phase 3)."""

import time
from pathlib import Path
import cv2
import numpy as np
import pytest
from PIL import Image

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.models import Frame, Keypoint, PoseTransform, RigModel
from py_action_sprite.core.engines.base import IAnimationEngine
from py_action_sprite.core.engines.animated_drawings import AnimatedDrawingsEngine


@pytest.fixture
def synthetic_character_image():
    """Create a 200x300 synthetic humanoid character with distinct RGBA regions."""
    h, w = 300, 200
    img = np.zeros((h, w, 4), dtype=np.uint8)

    # Head (circle around x=100, y=40, r=25)
    cv2.circle(img, (100, 40), 25, (255, 200, 150, 255), -1)

    # Torso (rect from x=75, y=70 to x=125, y=170)
    cv2.rectangle(img, (75, 70), (125, 170), (50, 100, 200, 255), -1)

    # Left Arm: Upper (rect x=50..75, y=75..120) & Lower (rect x=45..70, y=120..165)
    cv2.rectangle(img, (50, 75), (75, 120), (200, 50, 50, 255), -1)
    cv2.rectangle(img, (45, 120), (70, 165), (220, 70, 70, 255), -1)

    # Right Arm: Upper (rect x=125..150, y=75..120) & Lower (rect x=130..155, y=120..165)
    cv2.rectangle(img, (125, 75), (150, 120), (200, 50, 50, 255), -1)
    cv2.rectangle(img, (130, 120), (155, 165), (220, 70, 70, 255), -1)

    # Left Leg: Thigh (rect x=75..95, y=170..230) & Shin (rect x=75..95, y=230..290)
    cv2.rectangle(img, (75, 170), (95, 230), (50, 150, 50, 255), -1)
    cv2.rectangle(img, (75, 230), (95, 290), (70, 180, 70, 255), -1)

    # Right Leg: Thigh (rect x=105..125, y=170..230) & Shin (rect x=105..125, y=230..290)
    cv2.rectangle(img, (105, 170), (125, 230), (50, 150, 50, 255), -1)
    cv2.rectangle(img, (105, 230), (125, 290), (70, 180, 70, 255), -1)

    return img


@pytest.fixture
def synthetic_rig():
    """Synthetic RigModel with keypoints."""
    keypoints = {
        "head": Keypoint(name="head", x=100.0, y=40.0),
        "neck": Keypoint(name="neck", x=100.0, y=70.0),
        "torso": Keypoint(name="torso", x=100.0, y=120.0),
        "root": Keypoint(name="root", x=100.0, y=170.0),
        "pelvis": Keypoint(name="pelvis", x=100.0, y=170.0),
        "left_shoulder": Keypoint(name="left_shoulder", x=70.0, y=85.0),
        "left_elbow": Keypoint(name="left_elbow", x=60.0, y=120.0),
        "left_hand": Keypoint(name="left_hand", x=55.0, y=165.0),
        "right_shoulder": Keypoint(name="right_shoulder", x=130.0, y=85.0),
        "right_elbow": Keypoint(name="right_elbow", x=140.0, y=120.0),
        "right_hand": Keypoint(name="right_hand", x=145.0, y=165.0),
        "left_hip": Keypoint(name="left_hip", x=85.0, y=170.0),
        "left_knee": Keypoint(name="left_knee", x=85.0, y=230.0),
        "left_foot": Keypoint(name="left_foot", x=85.0, y=290.0),
        "right_hip": Keypoint(name="right_hip", x=115.0, y=170.0),
        "right_knee": Keypoint(name="right_knee", x=115.0, y=230.0),
        "right_foot": Keypoint(name="right_foot", x=115.0, y=290.0),
    }
    return RigModel(keypoints=keypoints, root_keypoint="root")


class TestAnimatedDrawingsEngine:
    """Test suite for AnimatedDrawingsEngine headless layered puppet renderer."""

    def test_engine_interface_contract(self):
        """Verify AnimatedDrawingsEngine implements the IAnimationEngine interface."""
        engine = AnimatedDrawingsEngine()
        assert isinstance(engine, IAnimationEngine)
        assert engine.name == "animated_drawings"

    def test_render_frame_creates_valid_frame(self, synthetic_character_image, synthetic_rig):
        """Verify render_frame produces a valid Frame domain object."""
        engine = AnimatedDrawingsEngine()
        pose = PoseTransform(
            phase=0.25,
            joint_rotations={"left_hip": 25.0, "right_hip": -25.0},
            root_offset=(0.0, -2.0),
        )

        frame = engine.render_frame(
            image=synthetic_character_image,
            rig=synthetic_rig,
            pose=pose,
            frame_index=1,
            duration_ms=83.33,
        )

        assert isinstance(frame, Frame)
        assert frame.index == 1
        assert pytest.approx(frame.duration_ms, 0.1) == 83.33
        assert frame.width == synthetic_character_image.shape[1]
        assert frame.height == synthetic_character_image.shape[0]

        frame_np = frame.to_numpy()
        assert frame_np.shape[2] == 4
        assert np.count_nonzero(frame_np[:, :, 3]) > 0

    def test_zero_distortion_on_unmoved_torso(self, synthetic_character_image, synthetic_rig):
        """Verify that limb rotation does not distort torso pixels (solves rubber sheet bug)."""
        engine = AnimatedDrawingsEngine()

        # Pose where only legs rotate backwards, torso rotation is 0 and root offset is 0
        pose_legs_only = PoseTransform(
            phase=0.0,
            joint_rotations={"left_hip": -30.0, "right_hip": -30.0},
            root_offset=(0.0, 0.0),
        )

        frame = engine.render_frame(
            image=synthetic_character_image,
            rig=synthetic_rig,
            pose=pose_legs_only,
        )

        frame_np = frame.to_numpy()

        # Check torso interior region (x=80..120, y=90..150)
        # In original image, torso is solid RGB=(50, 100, 200, 255)
        orig_torso_patch = synthetic_character_image[90:150, 80:120]
        rendered_torso_patch = frame_np[90:150, 80:120]

        # In procedural single-mesh, adjacent rotating legs shear the lower torso.
        # In AnimatedDrawings layered puppet, torso interior must match 100% exactly!
        np.testing.assert_array_equal(orig_torso_patch, rendered_torso_patch)

    def test_dynamic_z_order_alternation(self, synthetic_character_image, synthetic_rig):
        """Verify that limb depth order changes dynamically based on stride forward/backward."""
        engine = AnimatedDrawingsEngine()

        # Pose A: Left leg forward (+30 deg), right leg backward (-30 deg)
        pose_left_forward = PoseTransform(
            phase=0.25,
            joint_rotations={"left_hip": 30.0, "right_hip": -30.0},
        )
        z_indices_a = engine.resolve_dynamic_z_indices(pose_left_forward)
        assert z_indices_a["left_leg_upper"] > z_indices_a["torso"]
        assert z_indices_a["right_leg_upper"] < z_indices_a["torso"]

        # Pose B: Right leg forward (+30 deg), left leg backward (-30 deg)
        pose_right_forward = PoseTransform(
            phase=0.75,
            joint_rotations={"left_hip": -30.0, "right_hip": 30.0},
        )
        z_indices_b = engine.resolve_dynamic_z_indices(pose_right_forward)
        assert z_indices_b["right_leg_upper"] > z_indices_b["torso"]
        assert z_indices_b["left_leg_upper"] < z_indices_b["torso"]

    def test_render_animation_frames_and_durations(self, synthetic_character_image, synthetic_rig):
        """Verify render_animation generates N frames with correct timing and phase."""
        engine = AnimatedDrawingsEngine()
        frames = engine.render_animation(
            image=synthetic_character_image,
            action="run",
            number_of_frames=8,
            rig=synthetic_rig,
            fps=12,
        )

        assert len(frames) == 8
        for i, f in enumerate(frames):
            assert f.index == i
            assert pytest.approx(f.duration_ms, 0.1) == 1000.0 / 12.0

    def test_real_fox_animation(self):
        """Verify animation generation on the real benchmark asset (examples/fox_after.png)."""
        fox_path = Path("examples/fox_after.png")
        if not fox_path.exists():
            pytest.skip("examples/fox_after.png not found")

        engine = AnimatedDrawingsEngine()
        frames = engine.render_animation(
            image=fox_path,
            action="run",
            number_of_frames=8,
            fps=12,
        )

        assert len(frames) == 8
        first_frame = frames[0]
        assert first_frame.width > 0
        assert first_frame.height > 0
        for f in frames:
            assert f.size == first_frame.size

    def test_latency_benchmark(self, synthetic_character_image, synthetic_rig):
        """Verify that rendering an 8-frame animation completes in under 150ms on CPU."""
        engine = AnimatedDrawingsEngine()

        t0 = time.perf_counter()
        frames = engine.render_animation(
            image=synthetic_character_image,
            action="run",
            number_of_frames=8,
            rig=synthetic_rig,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert len(frames) == 8
        # Should be well under 150ms
        assert elapsed_ms < 150.0, f"Rendering 8 frames took {elapsed_ms:.1f}ms (expected < 150ms)"

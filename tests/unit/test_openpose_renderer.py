"""Unit tests for OpenPose skeleton visualizer and strip renderer (Phase 1)."""

import numpy as np
import pytest
from PIL import Image

from py_action_sprite.core.actions.run import RunCycleAction
from py_action_sprite.core.motion.openpose_renderer import OpenPoseRenderer
from py_action_sprite.domain.enums import ActionType, JointType
from py_action_sprite.domain.models import Bone, Keypoint, RigModel


@pytest.fixture
def sample_keypoints_dict():
    """Sample dictionary of character joint coordinates in 256x256 space."""
    return {
        "head": (128.0, 40.0),
        "neck": (128.0, 70.0),
        "right_shoulder": (100.0, 85.0),
        "right_elbow": (85.0, 120.0),
        "right_hand": (80.0, 155.0),
        "left_shoulder": (156.0, 85.0),
        "left_elbow": (171.0, 120.0),
        "left_hand": (176.0, 155.0),
        "pelvis": (128.0, 140.0),
        "torso": (128.0, 105.0),
        "right_hip": (110.0, 145.0),
        "right_knee": (105.0, 190.0),
        "right_foot": (100.0, 230.0),
        "left_hip": (146.0, 145.0),
        "left_knee": (151.0, 190.0),
        "left_foot": (156.0, 230.0),
    }


@pytest.fixture
def simple_rig(sample_keypoints_dict):
    """Fixture providing a minimal RigModel with keypoints and bones."""
    kps = {name: Keypoint(name=name, x=pt[0], y=pt[1]) for name, pt in sample_keypoints_dict.items()}
    bones = [
        Bone(name="neck", parent_joint="neck", child_joint="head", length=30.0),
        Bone(name="spine", parent_joint="pelvis", child_joint="torso", length=35.0),
        Bone(name="right_upper_arm", parent_joint="right_shoulder", child_joint="right_elbow", length=35.0),
        Bone(name="right_forearm", parent_joint="right_elbow", child_joint="right_hand", length=35.0),
        Bone(name="left_upper_arm", parent_joint="left_shoulder", child_joint="left_elbow", length=35.0),
        Bone(name="left_forearm", parent_joint="left_elbow", child_joint="left_hand", length=35.0),
        Bone(name="right_thigh", parent_joint="right_hip", child_joint="right_knee", length=45.0),
        Bone(name="right_shin", parent_joint="right_knee", child_joint="right_foot", length=40.0),
        Bone(name="left_thigh", parent_joint="left_hip", child_joint="left_knee", length=45.0),
        Bone(name="left_shin", parent_joint="left_knee", child_joint="left_foot", length=40.0),
    ]
    return RigModel(keypoints=kps, bones=bones, root_keypoint="pelvis", character_bbox=(60, 20, 140, 220))


def test_openpose_renderer_initialization():
    """Verify renderer instantiates with default parameters."""
    renderer = OpenPoseRenderer()
    assert renderer.limb_colors is not None
    assert len(renderer.limb_colors) == 18
    assert len(renderer.joint_colors) == 18
    assert len(renderer.limb_pairs) == 17


def test_map_joints_to_openpose(sample_keypoints_dict):
    """Verify mapping of PyActionSprite joint names to OpenPose 18 indices."""
    renderer = OpenPoseRenderer()
    mapped = renderer.map_joints_to_openpose(sample_keypoints_dict)

    # 0: Nose (from head), 1: Neck
    assert 0 in mapped
    assert 1 in mapped
    assert mapped[0] == (128.0, 40.0)
    assert mapped[1] == (128.0, 70.0)

    # Limbs
    assert mapped[2] == (100.0, 85.0)   # RShoulder
    assert mapped[3] == (85.0, 120.0)   # RElbow
    assert mapped[4] == (80.0, 155.0)   # RWrist
    assert mapped[5] == (156.0, 85.0)   # LShoulder
    assert mapped[6] == (171.0, 120.0)  # LElbow
    assert mapped[7] == (176.0, 155.0)  # LWrist

    # Legs
    assert mapped[8] == (110.0, 145.0)  # RHip
    assert mapped[9] == (105.0, 190.0)  # RKnee
    assert mapped[10] == (100.0, 230.0) # RAnkle
    assert mapped[11] == (146.0, 145.0) # LHip
    assert mapped[12] == (151.0, 190.0) # LKnee
    assert mapped[13] == (156.0, 230.0) # LAnkle


def test_render_single_frame(sample_keypoints_dict):
    """Verify rendering of a single OpenPose frame on black background."""
    renderer = OpenPoseRenderer()
    canvas = renderer.render_frame(sample_keypoints_dict, canvas_size=(256, 256))

    assert isinstance(canvas, np.ndarray)
    assert canvas.shape == (256, 256, 3)
    assert canvas.dtype == np.uint8

    # Background must be mostly black
    black_pixels = np.all(canvas == [0, 0, 0], axis=-1)
    assert np.mean(black_pixels) > 0.85  # Over 85% is black background

    # Skeletons must have non-zero pixels
    non_black = np.any(canvas > 0, axis=-1)
    assert np.sum(non_black) > 100


def test_render_single_frame_empty():
    """Verify rendering with empty keypoints yields pure black canvas."""
    renderer = OpenPoseRenderer()
    canvas = renderer.render_frame({}, canvas_size=(128, 128))

    assert canvas.shape == (128, 128, 3)
    assert np.all(canvas == 0)


def test_render_single_frame_partial():
    """Verify partial skeleton renders without raising exceptions."""
    renderer = OpenPoseRenderer()
    partial = {"head": (64.0, 30.0), "neck": (64.0, 50.0), "right_shoulder": (45.0, 60.0)}
    canvas = renderer.render_frame(partial, canvas_size=(128, 128))

    assert canvas.shape == (128, 128, 3)
    assert np.any(canvas > 0)


def test_render_strip(sample_keypoints_dict):
    """Verify rendering a multi-frame OpenPose strip canvas."""
    renderer = OpenPoseRenderer()
    frames = [sample_keypoints_dict] * 4

    strip = renderer.render_strip(frames, frame_size=(256, 256))
    assert isinstance(strip, np.ndarray)
    assert strip.shape == (256, 1024, 3)  # H=256, W=4*256=1024
    assert strip.dtype == np.uint8

    # Each of the 4 cells should contain non-black skeleton pixels
    for k in range(4):
        cell = strip[:, k * 256 : (k + 1) * 256, :]
        assert np.any(cell > 0), f"Frame cell {k} has no drawn skeleton"


def test_render_action_strip(simple_rig):
    """Verify rendering an OpenPose strip from an action trajectory."""
    renderer = OpenPoseRenderer()
    action = RunCycleAction()

    strip = renderer.render_action_strip(
        rig=simple_rig,
        action=action,
        number_of_frames=8,
        frame_size=(256, 256),
    )

    assert isinstance(strip, np.ndarray)
    assert strip.shape == (256, 2048, 3)  # 8 * 256 = 2048
    assert strip.dtype == np.uint8

    # Verify all 8 frames have content
    for k in range(8):
        cell = strip[:, k * 256 : (k + 1) * 256, :]
        assert np.any(cell > 0), f"Frame {k} in action strip is empty"


def test_render_action_strip_with_string_action(simple_rig):
    """Verify render_action_strip resolves action from string."""
    renderer = OpenPoseRenderer()
    strip = renderer.render_action_strip(
        rig=simple_rig,
        action="jump",
        number_of_frames=6,
        frame_size=(128, 128),
    )
    assert strip.shape == (128, 768, 3)  # 6 * 128 = 768


def test_map_joints_with_jointtype_enums():
    """Verify map_joints_to_openpose supports JointType enum keys."""
    renderer = OpenPoseRenderer()
    enum_kps = {
        JointType.HEAD: (100.0, 50.0),
        JointType.NECK: (100.0, 80.0),
        JointType.LEFT_SHOULDER: (130.0, 90.0),
        JointType.RIGHT_SHOULDER: (70.0, 90.0),
    }
    mapped = renderer.map_joints_to_openpose(enum_kps)
    assert mapped[0] == (100.0, 50.0)
    assert mapped[1] == (100.0, 80.0)
    assert mapped[5] == (130.0, 90.0)
    assert mapped[2] == (70.0, 90.0)


def test_to_pil_and_to_bytes(sample_keypoints_dict):
    """Verify serialization utilities to_pil and to_bytes."""
    renderer = OpenPoseRenderer()
    canvas = renderer.render_frame(sample_keypoints_dict, canvas_size=(128, 128))

    pil_img = renderer.to_pil(canvas)
    assert isinstance(pil_img, Image.Image)
    assert pil_img.size == (128, 128)
    assert pil_img.mode == "RGB"

    png_bytes = renderer.to_bytes(canvas, format="PNG")
    assert isinstance(png_bytes, bytes)
    assert len(png_bytes) > 0
    assert png_bytes.startswith(b"\x89PNG")  # PNG signature


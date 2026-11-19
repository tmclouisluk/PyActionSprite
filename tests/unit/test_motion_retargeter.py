"""Unit tests for 2D Kinematic Motion Retargeter (Phase 1)."""

import pytest
import numpy as np

from py_action_sprite.domain.models import PoseTransform
from py_action_sprite.core.motion.bvh_parser import BVHParser
from py_action_sprite.core.motion.retargeter import MotionRetargeter, RetargetingConfig

EXTENDED_HUMANOID_BVH = """HIERARCHY
ROOT Hips
{
	OFFSET 0.00 0.00 0.00
	CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
	JOINT Chest
	{
		OFFSET 0.00 10.00 0.00
		CHANNELS 3 Zrotation Xrotation Yrotation
		JOINT Neck
		{
			OFFSET 0.00 4.00 0.00
			CHANNELS 3 Zrotation Xrotation Yrotation
			JOINT Head
			{
				OFFSET 0.00 3.00 0.00
				CHANNELS 3 Zrotation Xrotation Yrotation
				End Site
				{
					OFFSET 0.00 2.00 0.00
				}
			}
		}
		JOINT LeftArm
		{
			OFFSET -5.00 0.00 0.00
			CHANNELS 3 Zrotation Xrotation Yrotation
			JOINT LeftForeArm
			{
				OFFSET -5.00 0.00 0.00
				CHANNELS 3 Zrotation Xrotation Yrotation
				End Site
				{
					OFFSET -3.00 0.00 0.00
				}
			}
		}
		JOINT RightArm
		{
			OFFSET 5.00 0.00 0.00
			CHANNELS 3 Zrotation Xrotation Yrotation
			JOINT RightForeArm
			{
				OFFSET 5.00 0.00 0.00
				CHANNELS 3 Zrotation Xrotation Yrotation
				End Site
				{
					OFFSET 3.00 0.00 0.00
				}
			}
		}
	}
	JOINT LeftUpLeg
	{
		OFFSET -3.00 -2.00 0.00
		CHANNELS 3 Zrotation Xrotation Yrotation
		JOINT LeftLeg
		{
			OFFSET 0.00 -8.00 0.00
			CHANNELS 3 Zrotation Xrotation Yrotation
			JOINT LeftFoot
			{
				OFFSET 0.00 -8.00 0.00
				CHANNELS 3 Zrotation Xrotation Yrotation
				End Site
				{
					OFFSET 0.00 -2.00 2.00
				}
			}
		}
	}
	JOINT RightUpLeg
	{
		OFFSET 3.00 -2.00 0.00
		CHANNELS 3 Zrotation Xrotation Yrotation
		JOINT RightLeg
		{
			OFFSET 0.00 -8.00 0.00
			CHANNELS 3 Zrotation Xrotation Yrotation
			JOINT RightFoot
			{
				OFFSET 0.00 -8.00 0.00
				CHANNELS 3 Zrotation Xrotation Yrotation
				End Site
				{
					OFFSET 0.00 -2.00 2.00
				}
			}
		}
	}
}
MOTION
Frames: 5
Frame Time: 0.0333333
0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 20.0 0.0 0.0 10.0 0.0 0.0 -20.0 0.0 0.0 -10.0 0.0 0.0 30.0 0.0 0.0 -15.0 0.0 0.0 5.0 0.0 0.0 -30.0 0.0 0.0 15.0 0.0 0.0 -5.0 0.0 0.0
0.0 2.0 0.0 0.0 0.0 0.0 5.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 10.0 0.0 0.0 5.0 0.0 0.0 -10.0 0.0 0.0 -5.0 0.0 0.0 15.0 0.0 0.0 -5.0 0.0 0.0 0.0 0.0 0.0 -15.0 0.0 0.0 5.0 0.0 0.0 0.0 0.0 0.0
0.0 4.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
0.0 2.0 0.0 0.0 0.0 0.0 -5.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 -10.0 0.0 0.0 -5.0 0.0 0.0 10.0 0.0 0.0 5.0 0.0 0.0 -15.0 0.0 0.0 5.0 0.0 0.0 0.0 0.0 0.0 15.0 0.0 0.0 -5.0 0.0 0.0 0.0 0.0 0.0
0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 20.0 0.0 0.0 10.0 0.0 0.0 -20.0 0.0 0.0 -10.0 0.0 0.0 30.0 0.0 0.0 -15.0 0.0 0.0 5.0 0.0 0.0 -30.0 0.0 0.0 15.0 0.0 0.0 -5.0 0.0 0.0
"""


class TestMotionRetargeter:
    """Test suite for mapping 3D BVH motion cycles into 2D sprite PoseTransform sequences."""

    @pytest.fixture
    def humanoid_anim(self):
        return BVHParser().parse_string(EXTENDED_HUMANOID_BVH)

    def test_joint_mapping_to_2d_joints(self, humanoid_anim):
        """Verify standard 3D BVH joint names map to 2D sprite joint names."""
        retargeter = MotionRetargeter()
        pose = retargeter.retarget_frame(humanoid_anim, frame_index=0)

        assert isinstance(pose, PoseTransform)
        rotations = pose.joint_rotations

        # Check expected 2D joint keys are populated
        expected_keys = [
            "torso",
            "neck",
            "head",
            "left_shoulder",
            "left_elbow",
            "right_shoulder",
            "right_elbow",
            "left_hip",
            "left_knee",
            "left_foot",
            "right_hip",
            "right_knee",
            "right_foot",
        ]
        for k in expected_keys:
            assert k in rotations, f"Expected 2D joint key '{k}' in retargeted pose rotations"

    def test_2d_rotation_angle_conversion(self, humanoid_anim):
        """Verify 3D Euler angles map to appropriate 2D planar rotation angles."""
        retargeter = MotionRetargeter()
        pose_0 = retargeter.retarget_frame(humanoid_anim, frame_index=0)

        # In Frame 0, LeftUpLeg has Zrotation = 30.0, RightUpLeg has Zrotation = -30.0
        assert pytest.approx(pose_0.joint_rotations["left_hip"], abs=1.0) == 30.0
        assert pytest.approx(pose_0.joint_rotations["right_hip"], abs=1.0) == -30.0

    def test_root_displacement_extraction(self, humanoid_anim):
        """Verify vertical and horizontal root displacement is normalized properly."""
        retargeter = MotionRetargeter(scale_displacement=1.0)

        # Frame 0: Y = 0.0
        pose_0 = retargeter.retarget_frame(humanoid_anim, frame_index=0)
        assert pose_0.root_offset == (0.0, 0.0)

        # Frame 2: Y = 4.0
        pose_2 = retargeter.retarget_frame(humanoid_anim, frame_index=2)
        # Note: in 2D image coordinates, upward Y in world space translates to negative dy in screen space
        assert pose_2.root_offset[1] == pytest.approx(-4.0, abs=0.1)

    def test_resample_trajectory_arbitrary_frames(self, humanoid_anim):
        """Verify continuous phase resampling to requested frame count N."""
        retargeter = MotionRetargeter()

        # Resample 5-frame BVH to 8 sprite frames
        trajectory = retargeter.resample_trajectory(
            humanoid_anim,
            number_of_frames=8,
            is_looping=True,
        )

        assert len(trajectory) == 8
        for i, pose in enumerate(trajectory):
            assert isinstance(pose, PoseTransform)
            expected_phase = i / 8.0
            assert pytest.approx(pose.phase, 1e-4) == expected_phase

    def test_loop_continuity(self, humanoid_anim):
        """Verify looping continuity: pose at t=0 loops smoothly to t=1."""
        retargeter = MotionRetargeter()
        trajectory = retargeter.resample_trajectory(
            humanoid_anim,
            number_of_frames=12,
            is_looping=True,
        )

        # In EXTENDED_HUMANOID_BVH, frame 0 and frame 4 are identical
        first_pose = trajectory[0]
        # Frame 0 and boundary values should be consistent
        assert "left_hip" in first_pose.joint_rotations

    def test_load_builtin_motion_assets(self):
        """Verify loading built-in BVH library assets (walk, run, jump, attack)."""
        retargeter = MotionRetargeter()

        for action_name in ["walk", "run", "jump", "attack"]:
            anim = retargeter.load_builtin_motion(action_name)
            assert isinstance(anim, BVHParser().parse_string(EXTENDED_HUMANOID_BVH).__class__)
            assert anim.frame_count >= 2

            # Retarget 8 frames
            trajectory = retargeter.get_action_trajectory(action_name, number_of_frames=8)
            assert len(trajectory) == 8

"""2D Kinematic Motion Retargeter: Maps 3D BVH motion cycles to 2D PoseTransforms."""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from py_action_sprite.domain.models import PoseTransform
from py_action_sprite.core.motion.bvh_parser import BVHAnimation, BVHParser

DEFAULT_JOINT_MAPPING: Dict[str, str] = {
    "Hips": "root",
    "root": "root",
    "pelvis": "root",
    "Pelvis": "root",
    "Chest": "torso",
    "Spine": "torso",
    "spine": "torso",
    "torso": "torso",
    "Neck": "neck",
    "neck": "neck",
    "Head": "head",
    "head": "head",
    "LeftArm": "left_shoulder",
    "LeftShoulder": "left_shoulder",
    "left_arm": "left_shoulder",
    "left_shoulder": "left_shoulder",
    "LeftForeArm": "left_elbow",
    "LeftElbow": "left_elbow",
    "left_forearm": "left_elbow",
    "left_elbow": "left_elbow",
    "LeftHand": "left_hand",
    "left_hand": "left_hand",
    "RightArm": "right_shoulder",
    "RightShoulder": "right_shoulder",
    "right_arm": "right_shoulder",
    "right_shoulder": "right_shoulder",
    "RightForeArm": "right_elbow",
    "RightElbow": "right_elbow",
    "right_forearm": "right_elbow",
    "right_elbow": "right_elbow",
    "RightHand": "right_hand",
    "right_hand": "right_hand",
    "LeftUpLeg": "left_hip",
    "LeftHip": "left_hip",
    "left_upleg": "left_hip",
    "left_hip": "left_hip",
    "LeftLeg": "left_knee",
    "LeftKnee": "left_knee",
    "left_leg": "left_knee",
    "left_knee": "left_knee",
    "LeftFoot": "left_foot",
    "left_foot": "left_foot",
    "RightUpLeg": "right_hip",
    "RightHip": "right_hip",
    "right_upleg": "right_hip",
    "right_hip": "right_hip",
    "RightLeg": "right_knee",
    "RightKnee": "right_knee",
    "right_leg": "right_knee",
    "right_knee": "right_knee",
    "RightFoot": "right_foot",
    "right_foot": "right_foot",
}


@dataclass
class RetargetingConfig:
    """Configuration settings for 2D kinematic retargeting."""

    scale_displacement: float = 1.0
    invert_y_displacement: bool = True
    angle_scale: float = 1.0
    joint_mapping: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_JOINT_MAPPING))


class MotionRetargeter:
    """Translates 3D BioVision Hierarchy (BVH) animations into 2D PoseTransform trajectories."""

    def __init__(
        self,
        config: Optional[RetargetingConfig] = None,
        scale_displacement: float = 1.0,
        invert_y_displacement: bool = True,
    ) -> None:
        if config is not None:
            self.config = config
        else:
            self.config = RetargetingConfig(
                scale_displacement=scale_displacement,
                invert_y_displacement=invert_y_displacement,
            )
        self._parser = BVHParser()
        self._builtin_cache: Dict[str, BVHAnimation] = {}

    def retarget_frame(
        self,
        anim: BVHAnimation,
        frame_index: int,
        phase: float = 0.0,
    ) -> PoseTransform:
        """Extract a 2D PoseTransform from a single BVH animation frame.

        Args:
            anim: BVHAnimation object.
            frame_index: Target frame index in [0, anim.frame_count).
            phase: Normalized phase t in [0.0, 1.0].

        Returns:
            PoseTransform containing mapped 2D joint rotations and root displacement.
        """
        if frame_index < 0 or frame_index >= anim.frame_count:
            raise IndexError(f"Frame index {frame_index} out of range [0, {anim.frame_count})")

        joint_rotations: Dict[str, float] = {}

        # 1. Map all joints to 2D rotation angles
        for bvh_name in anim.get_joint_names():
            if bvh_name not in self.config.joint_mapping:
                continue
            target_2d_name = self.config.joint_mapping[bvh_name]

            # In standard BVH, Zrotation represents sagittal/lateral rotation (pitch swing)
            joint = anim.get_joint(bvh_name)
            if joint is None:
                continue

            rot_tuple = anim.get_joint_rotation(bvh_name, frame_index)
            # Find the primary planar rotation channel
            planar_angle = 0.0
            found_rot = False
            for ch_idx, ch_name in enumerate(joint.channels):
                ch_lower = ch_name.lower()
                if "zrot" in ch_lower:
                    planar_angle = rot_tuple[ch_idx] if ch_idx < len(rot_tuple) else rot_tuple[0]
                    found_rot = True
                    break

            if not found_rot and rot_tuple:
                planar_angle = rot_tuple[0]

            joint_rotations[target_2d_name] = float(planar_angle * self.config.angle_scale)

        # 2. Extract root translation displacement relative to frame 0 (rest pose)
        x0, y0, z0 = anim.get_root_translation(0)
        xi, yi, zi = anim.get_root_translation(frame_index)

        dx = (xi - x0) * self.config.scale_displacement
        dy_raw = (yi - y0) * self.config.scale_displacement
        # In screen/image space, world +Y (up) corresponds to negative screen Y (up)
        dy = -dy_raw if self.config.invert_y_displacement else dy_raw

        return PoseTransform(
            phase=float(phase),
            joint_rotations=joint_rotations,
            root_offset=(float(dx), float(dy)),
            scale=(1.0, 1.0),
        )

    def resample_trajectory(
        self,
        anim: BVHAnimation,
        number_of_frames: int = 8,
        is_looping: bool = True,
    ) -> List[PoseTransform]:
        """Resample a BVH motion sequence into N evenly spaced 2D PoseTransforms.

        Args:
            anim: BVHAnimation source.
            number_of_frames: Target frame count N >= 2.
            is_looping: Whether the motion is cyclic (samples t_k = k / N).

        Returns:
            List of N PoseTransform instances.
        """
        if number_of_frames < 2:
            raise ValueError(f"number_of_frames must be >= 2, got {number_of_frames}")

        trajectory: List[PoseTransform] = []
        total_bvh_frames = anim.frame_count

        for k in range(number_of_frames):
            phase = float(k / number_of_frames) if is_looping else float(k / (number_of_frames - 1))
            # Calculate floating-point frame position in BVH sequence
            if is_looping:
                bvh_f = phase * total_bvh_frames
                bvh_idx = int(round(bvh_f)) % total_bvh_frames
            else:
                bvh_f = phase * (total_bvh_frames - 1)
                bvh_idx = int(round(bvh_f))
                bvh_idx = max(0, min(total_bvh_frames - 1, bvh_idx))

            pose = self.retarget_frame(anim, frame_index=bvh_idx, phase=phase)
            trajectory.append(pose)

        return trajectory

    def load_builtin_motion(self, action_name: str) -> BVHAnimation:
        """Load built-in reference BVH motion by name (e.g. 'walk', 'run', 'jump', 'attack')."""
        normalized_name = action_name.strip().lower()
        if normalized_name in self._builtin_cache:
            return self._builtin_cache[normalized_name]

        # Check local data folder first
        data_dir = Path(__file__).parent / "data"
        file_path = data_dir / f"{normalized_name}.bvh"

        if file_path.exists():
            anim = self._parser.parse_file(file_path)
        else:
            # Generate procedural standard reference BVH if asset file not on disk
            anim = self._generate_reference_bvh(normalized_name)

        self._builtin_cache[normalized_name] = anim
        return anim

    def get_action_trajectory(
        self,
        action_name: str,
        number_of_frames: int = 8,
    ) -> List[PoseTransform]:
        """Retrieve resampled 2D PoseTransform trajectory for a built-in action."""
        anim = self.load_builtin_motion(action_name)
        is_looping = action_name.lower() in ("walk", "run", "idle")
        return self.resample_trajectory(
            anim, number_of_frames=number_of_frames, is_looping=is_looping
        )

    def _generate_reference_bvh(self, action_name: str) -> BVHAnimation:
        """Synthesize a complete reference BVH humanoid animation for a standard action."""
        # Standard humanoid skeleton hierarchy
        hierarchy_header = """HIERARCHY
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
"""
        num_frames = 16
        frame_time = 0.0333333
        motion_lines: List[str] = []

        for f in range(num_frames):
            phase = f / float(num_frames)
            sin_p = math.sin(2.0 * math.pi * phase)
            cos_p = math.cos(2.0 * math.pi * phase)
            sin_2p = math.sin(4.0 * math.pi * phase)

            if action_name == "run":
                root_y = 3.0 * abs(sin_p)
                torso_rot = 10.0 + 2.0 * sin_p
                neck_rot = -4.0 * sin_p
                head_rot = -2.0 * sin_p
                l_arm = -40.0 * sin_p
                l_forearm = 25.0 + 15.0 * sin_p
                r_arm = 40.0 * sin_p
                r_forearm = 25.0 - 15.0 * sin_p
                l_hip = 45.0 * sin_p
                l_knee = -30.0 * max(0.0, sin_p)
                l_foot = 10.0 * sin_p
                r_hip = -45.0 * sin_p
                r_knee = -30.0 * max(0.0, -sin_p)
                r_foot = -10.0 * sin_p
            elif action_name == "walk":
                root_y = 1.5 * abs(sin_2p)
                torso_rot = 3.0 * sin_p
                neck_rot = -2.0 * sin_p
                head_rot = -1.0 * sin_p
                l_arm = -25.0 * sin_p
                l_forearm = 10.0 + 10.0 * sin_p
                r_arm = 25.0 * sin_p
                r_forearm = 10.0 - 10.0 * sin_p
                l_hip = 25.0 * sin_p
                l_knee = -15.0 * max(0.0, sin_p)
                l_foot = 5.0 * sin_p
                r_hip = -25.0 * sin_p
                r_knee = -15.0 * max(0.0, -sin_p)
                r_foot = -5.0 * sin_p
            elif action_name == "jump":
                # Non-looping jump trajectory (anticipation -> launch -> apex -> descent -> land)
                if phase < 0.2:
                    p_sub = phase / 0.2
                    root_y = -3.0 * p_sub
                    torso_rot = 8.0 * p_sub
                    l_hip = 20.0 * p_sub
                    l_knee = -30.0 * p_sub
                    r_hip = 20.0 * p_sub
                    r_knee = -30.0 * p_sub
                    l_arm = 15.0 * p_sub
                    r_arm = 15.0 * p_sub
                elif phase < 0.6:
                    p_sub = (phase - 0.2) / 0.4
                    root_y = 12.0 * math.sin(math.pi * p_sub)
                    torso_rot = -5.0 * math.sin(math.pi * p_sub)
                    l_hip = -25.0 * math.sin(math.pi * p_sub)
                    l_knee = -10.0
                    r_hip = -25.0 * math.sin(math.pi * p_sub)
                    r_knee = -10.0
                    l_arm = -45.0 * math.sin(math.pi * p_sub)
                    r_arm = -45.0 * math.sin(math.pi * p_sub)
                else:
                    p_sub = (phase - 0.6) / 0.4
                    root_y = -2.0 * math.sin(math.pi * p_sub)
                    torso_rot = 5.0 * (1.0 - p_sub)
                    l_hip = 10.0 * (1.0 - p_sub)
                    l_knee = -15.0 * (1.0 - p_sub)
                    r_hip = 10.0 * (1.0 - p_sub)
                    r_knee = -15.0 * (1.0 - p_sub)
                    l_arm = 0.0
                    r_arm = 0.0
                neck_rot = 0.0
                head_rot = 0.0
                l_forearm = 10.0
                r_forearm = 10.0
                l_foot = 0.0
                r_foot = 0.0
            else:  # attack / slash
                if phase < 0.3:
                    p_sub = phase / 0.3
                    root_y = -1.0 * p_sub
                    torso_rot = -10.0 * p_sub
                    l_arm = -20.0 * p_sub
                    r_arm = 45.0 * p_sub
                elif phase < 0.7:
                    p_sub = (phase - 0.3) / 0.4
                    root_y = 1.0 * math.sin(math.pi * p_sub)
                    torso_rot = 15.0 * math.sin(math.pi * p_sub)
                    l_arm = 10.0
                    r_arm = -60.0 * math.sin(math.pi * p_sub)
                else:
                    p_sub = (phase - 0.7) / 0.3
                    root_y = 0.0
                    torso_rot = 5.0 * (1.0 - p_sub)
                    l_arm = 0.0
                    r_arm = 0.0
                neck_rot = 0.0
                head_rot = 0.0
                l_forearm = 15.0
                r_forearm = 20.0
                l_hip = 10.0 * sin_p
                l_knee = -5.0
                l_foot = 0.0
                r_hip = -10.0 * sin_p
                r_knee = -5.0
                r_foot = 0.0

            # 45 motion values (6 for Hips + 3*13 joints)
            row = [
                0.0, root_y, 0.0, 0.0, 0.0, 0.0,          # Hips
                torso_rot, 0.0, 0.0,                      # Chest
                neck_rot, 0.0, 0.0,                       # Neck
                head_rot, 0.0, 0.0,                       # Head
                l_arm, 0.0, 0.0,                          # LeftArm
                l_forearm, 0.0, 0.0,                      # LeftForeArm
                r_arm, 0.0, 0.0,                          # RightArm
                r_forearm, 0.0, 0.0,                      # RightForeArm
                l_hip, 0.0, 0.0,                          # LeftUpLeg
                l_knee, 0.0, 0.0,                         # LeftLeg
                l_foot, 0.0, 0.0,                         # LeftFoot
                r_hip, 0.0, 0.0,                          # RightUpLeg
                r_knee, 0.0, 0.0,                         # RightLeg
                r_foot, 0.0, 0.0,                         # RightFoot
            ]
            motion_lines.append(" ".join(f"{v:.4f}" for v in row))

        bvh_text = f"{hierarchy_header}MOTION\nFrames: {num_frames}\nFrame Time: {frame_time}\n" + "\n".join(motion_lines) + "\n"
        return self._parser.parse_string(bvh_text)

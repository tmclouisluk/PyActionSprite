"""Hurt and Dash kinematic actions."""

import math
from typing import Dict

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.models import PoseTransform
from py_action_sprite.core.actions.base import KinematicAction


class HurtAction(KinematicAction):
    """Kinematic reaction when character takes damage."""

    action_type = ActionType.HURT
    is_looping = False

    def get_pose(self, phase: float) -> PoseTransform:
        t = max(0.0, min(1.0, float(phase)))
        u = t
        sin_u = math.sin(math.pi * u)

        # Knocked backwards and slightly up
        dx = -12.0 * sin_u
        dy = -4.0 * sin_u

        # Arch backwards
        torso = -18.0 * sin_u
        chest = -15.0 * sin_u
        head = 15.0 * sin_u

        # Arms flail outward
        left_shoulder = -30.0 * sin_u
        right_shoulder = -30.0 * sin_u
        left_elbow = 40.0 * sin_u
        right_elbow = 40.0 * sin_u

        left_knee = 15.0 * sin_u
        right_knee = 15.0 * sin_u

        joint_rotations: Dict[str, float] = {
            "root": 0.0,
            "pelvis": 0.0,
            "torso": torso,
            "chest": chest,
            "neck": 0.0,
            "head": head,
            "left_shoulder": left_shoulder,
            "left_elbow": left_elbow,
            "left_hand": 0.0,
            "right_shoulder": right_shoulder,
            "right_elbow": right_elbow,
            "right_hand": 0.0,
            "left_hip": -5.0 * sin_u,
            "left_knee": left_knee,
            "left_foot": 0.0,
            "right_hip": -5.0 * sin_u,
            "right_knee": right_knee,
            "right_foot": 0.0,
        }

        return PoseTransform(
            phase=t,
            joint_rotations=joint_rotations,
            root_offset=(dx, dy),
            scale=(1.0, 1.0),
        )


class DashAction(KinematicAction):
    """Kinematic rapid dash / air dash."""

    action_type = ActionType.DASH
    is_looping = False

    def get_pose(self, phase: float) -> PoseTransform:
        t = max(0.0, min(1.0, float(phase)))
        u = t
        sin_u = math.sin(math.pi * u)

        # Fast horizontal shift
        dx = 25.0 * sin_u
        dy = -2.0 * sin_u

        # Heavy aerodynamic forward lean
        torso = 25.0 * sin_u
        chest = 22.0 * sin_u
        head = -15.0 * sin_u

        # Arms trailing back aerodynamically
        left_shoulder = -50.0 * sin_u
        right_shoulder = -50.0 * sin_u
        left_elbow = 15.0
        right_elbow = 15.0

        # Legs driving
        left_hip = 30.0 * sin_u
        right_hip = -30.0 * sin_u
        left_knee = 35.0 * sin_u
        right_knee = 15.0 * sin_u

        joint_rotations: Dict[str, float] = {
            "root": 0.0,
            "pelvis": 0.0,
            "torso": torso,
            "chest": chest,
            "neck": 0.0,
            "head": head,
            "left_shoulder": left_shoulder,
            "left_elbow": left_elbow,
            "left_hand": 0.0,
            "right_shoulder": right_shoulder,
            "right_elbow": right_elbow,
            "right_hand": 0.0,
            "left_hip": left_hip,
            "left_knee": left_knee,
            "left_foot": 0.0,
            "right_hip": right_hip,
            "right_knee": right_knee,
            "right_foot": 0.0,
        }

        return PoseTransform(
            phase=t,
            joint_rotations=joint_rotations,
            root_offset=(dx, dy),
            scale=(1.0, 1.0),
        )

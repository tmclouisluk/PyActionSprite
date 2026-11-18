"""Walk cycle kinematic action implementation."""

import math
from typing import Dict

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.models import PoseTransform
from py_action_sprite.core.actions.base import KinematicAction


class WalkCycleAction(KinematicAction):
    """Parametric walk cycle kinematic generator.

    Simulates a steady bipedal walking gait characterized by:
    - Moderate leg swinging (+-25 deg) in anti-phase.
    - Synchronized arm swinging (+-22 deg) counter-balancing strides.
    - Subtle vertical bobbing (3-4px) at 2x stride frequency.
    - Subtle forward torso lean (~4 deg).
    - Heel-to-toe contact rotation.
    - Seamless cyclic continuity (t=0 matches t=1).
    """

    action_type = ActionType.WALK
    is_looping = True

    def __init__(
        self,
        leg_amplitude: float = 25.0,
        arm_amplitude: float = 22.0,
        torso_lean: float = 4.0,
        bobbing_height: float = 3.5,
    ):
        self.leg_amplitude = leg_amplitude
        self.arm_amplitude = arm_amplitude
        self.torso_lean = torso_lean
        self.bobbing_height = bobbing_height

    def get_pose(self, phase: float) -> PoseTransform:
        """Evaluate walking skeletal pose at normalized phase t in [0.0, 1.0]."""
        theta = 2.0 * math.pi * phase
        theta_2x = 4.0 * math.pi * phase

        # 1. Legs
        left_hip = self.leg_amplitude * math.sin(theta)
        right_hip = -self.leg_amplitude * math.sin(theta)

        left_knee = 15.0 + 15.0 * math.sin(theta - math.pi / 2.0)
        right_knee = 15.0 + 15.0 * math.sin(theta + math.pi / 2.0)

        left_foot = 10.0 * math.sin(theta)
        right_foot = -10.0 * math.sin(theta)

        # 2. Arms
        left_shoulder = -self.arm_amplitude * math.sin(theta)
        right_shoulder = self.arm_amplitude * math.sin(theta)

        left_elbow = 20.0 + 10.0 * math.sin(theta)
        right_elbow = 20.0 - 10.0 * math.sin(theta)

        left_hand = 5.0 * math.sin(theta)
        right_hand = -5.0 * math.sin(theta)

        # 3. Torso, Neck, Head
        torso = self.torso_lean + 1.0 * math.sin(theta_2x)
        chest = self.torso_lean + 0.5 * math.sin(theta_2x)
        neck = -2.0
        head = -2.0
        root = 1.0 * math.sin(theta)

        # 4. Vertical bobbing
        dy = self.bobbing_height * (math.sin(theta) ** 2)
        dx = 0.0

        joint_rotations: Dict[str, float] = {
            "root": root,
            "pelvis": root,
            "torso": torso,
            "chest": chest,
            "neck": neck,
            "head": head,
            "left_shoulder": left_shoulder,
            "left_elbow": left_elbow,
            "left_hand": left_hand,
            "right_shoulder": right_shoulder,
            "right_elbow": right_elbow,
            "right_hand": right_hand,
            "left_hip": left_hip,
            "left_knee": left_knee,
            "left_foot": left_foot,
            "right_hip": right_hip,
            "right_knee": right_knee,
            "right_foot": right_foot,
        }

        return PoseTransform(
            phase=phase,
            joint_rotations=joint_rotations,
            root_offset=(dx, dy),
            scale=(1.0, 1.0),
        )

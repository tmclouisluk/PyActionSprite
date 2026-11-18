"""Run cycle kinematic action implementation."""

import math
from typing import Dict, Tuple

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.models import PoseTransform
from py_action_sprite.core.actions.base import KinematicAction


class RunCycleAction(KinematicAction):
    """Parametric run cycle kinematic generator.

    Simulates an athletic running cycle characterized by:
    - High amplitude leg swinging (+-45 deg) in strict anti-phase.
    - Synchronized arm swinging (+-35 deg) counter-balanced against leg movement.
    - Constant athletic forward torso lean (~10 deg).
    - Vertical root bounce at 2x stride frequency (dual-peak per full cycle).
    - Seamless cyclic continuity (t=0 matches t=1).
    """

    action_type = ActionType.RUN
    is_looping = True

    def __init__(
        self,
        leg_amplitude: float = 45.0,
        arm_amplitude: float = 35.0,
        torso_lean: float = 10.0,
        bounce_height: float = 8.0,
    ):
        self.leg_amplitude = leg_amplitude
        self.arm_amplitude = arm_amplitude
        self.torso_lean = torso_lean
        self.bounce_height = bounce_height

    def get_pose(self, phase: float) -> PoseTransform:
        """Evaluate running skeletal pose at normalized phase t in [0.0, 1.0]."""
        # Periodic harmonic base angles
        theta = 2.0 * math.pi * phase
        theta_2x = 4.0 * math.pi * phase

        # 1. Legs (Anti-phase oscillation)
        left_hip = self.leg_amplitude * math.sin(theta)
        right_hip = -self.leg_amplitude * math.sin(theta)

        # Knees flex when leg swings back and during clearance
        left_knee = 25.0 + 25.0 * math.sin(theta - math.pi / 2.0)
        right_knee = 25.0 + 25.0 * math.sin(theta + math.pi / 2.0)

        # Ankle / Foot flexion
        left_foot = 15.0 * math.sin(theta)
        right_foot = -15.0 * math.sin(theta)

        # 2. Arms (Opposite phase to legs for counter-balance)
        left_shoulder = -self.arm_amplitude * math.sin(theta)
        right_shoulder = self.arm_amplitude * math.sin(theta)

        # Elbows bent naturally during sprint
        left_elbow = 40.0 + 15.0 * math.sin(theta)
        right_elbow = 40.0 - 15.0 * math.sin(theta)

        left_hand = 10.0 * math.sin(theta)
        right_hand = -10.0 * math.sin(theta)

        # 3. Torso, Neck, Head
        torso = self.torso_lean + 2.0 * math.sin(theta_2x)
        chest = self.torso_lean + 1.0 * math.sin(theta_2x)
        neck = -4.0 - 1.0 * math.sin(theta_2x)
        head = -6.0 - 1.0 * math.sin(theta_2x)
        root = 2.0 * math.sin(theta)

        # 4. Vertical root bounce (2x frequency: dual bounce per full 2-step stride)
        # Using sin^2(theta) guarantees exactly 2 peaks at t=0.25 and t=0.75
        dy = self.bounce_height * (math.sin(theta) ** 2)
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

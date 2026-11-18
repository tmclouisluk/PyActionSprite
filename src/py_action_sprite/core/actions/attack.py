"""Attack (slash / strike) kinematic action implementation."""

import math
from typing import Dict

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.models import PoseTransform
from py_action_sprite.core.actions.base import KinematicAction


class AttackAction(KinematicAction):
    """Parametric attack (slash / strike) kinematic generator.

    Simulates an explosive martial slash characterized by:
    1. Windup / Coil (t in [0.0, 0.30)):
       - Body coils back, striking arm cocks backward, weight shifts back.
    2. Explosive Strike (t in [0.30, 0.60)):
       - Torso snaps forward, striking arm slashes powerfully across, weight lunges forward.
    3. Follow-through & Recovery (t in [0.60, 1.0]):
       - Deceleration of momentum, recovery of stance back to neutral ready.
    """

    action_type = ActionType.ATTACK
    is_looping = False

    def __init__(
        self,
        slash_amplitude: float = 70.0,
        lunge_distance: float = 15.0,
    ):
        self.slash_amplitude = slash_amplitude
        self.lunge_distance = lunge_distance

    def get_pose(self, phase: float) -> PoseTransform:
        """Evaluate attack skeletal pose at normalized phase t in [0.0, 1.0]."""
        t = max(0.0, min(1.0, float(phase)))

        root = 0.0
        pelvis = 0.0
        torso = 0.0
        chest = 0.0
        neck = 0.0
        head = 0.0
        left_shoulder = 0.0
        left_elbow = 15.0
        left_hand = 0.0
        right_shoulder = 0.0
        right_elbow = 20.0
        right_hand = 0.0
        left_hip = 0.0
        left_knee = 5.0
        left_foot = 0.0
        right_hip = 0.0
        right_knee = 5.0
        right_foot = 0.0
        dx = 0.0
        dy = 0.0

        if t < 0.30:
            # Windup / Coil
            u = t / 0.30
            sin_u = math.sin(math.pi * u)

            # Shift weight back
            dx = -5.0 * sin_u
            dy = 2.0 * sin_u

            torso = -12.0 * sin_u
            chest = -10.0 * sin_u
            head = 5.0 * sin_u

            # Striking arm (right) cocks back
            right_shoulder = -45.0 * sin_u
            right_elbow = 60.0 * sin_u

            # Off-hand balances forward
            left_shoulder = 20.0 * sin_u

            left_hip = -10.0 * sin_u
            right_hip = 10.0 * sin_u
            left_knee = 15.0 * sin_u
            right_knee = 5.0 * sin_u

        elif t < 0.60:
            # Explosive Strike
            u = (t - 0.30) / 0.30
            sin_u = math.sin(math.pi * u)

            # Lunge forward
            dx = self.lunge_distance * sin_u
            dy = -2.0 * sin_u

            # Snap torso forward into slash
            torso = 20.0 * sin_u
            chest = 18.0 * sin_u
            head = -10.0 * sin_u

            # Striking arm slashes across with high velocity
            right_shoulder = self.slash_amplitude * sin_u
            right_elbow = 20.0 * (1.0 - sin_u) + 10.0
            right_hand = 20.0 * sin_u

            left_shoulder = -25.0 * sin_u
            left_elbow = 30.0 * sin_u

            left_hip = 15.0 * sin_u
            right_hip = -15.0 * sin_u
            left_knee = 25.0 * sin_u
            right_knee = 10.0 * sin_u

        else:
            # Follow-through & Recovery
            u = (t - 0.60) / 0.40
            decay = 1.0 - u

            dx = (self.lunge_distance * 0.5) * decay
            torso = 10.0 * decay
            chest = 8.0 * decay
            head = -4.0 * decay

            right_shoulder = (self.slash_amplitude * 0.4) * decay
            right_elbow = 15.0 * decay
            left_shoulder = -10.0 * decay

            left_knee = 10.0 * decay
            right_knee = 5.0 * decay

        joint_rotations: Dict[str, float] = {
            "root": root,
            "pelvis": pelvis,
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
            phase=t,
            joint_rotations=joint_rotations,
            root_offset=(dx, dy),
            scale=(1.0, 1.0),
        )

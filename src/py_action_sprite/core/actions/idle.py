"""Idle stance kinematic action implementation."""

import math
from typing import Dict

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.models import PoseTransform
from py_action_sprite.core.actions.base import KinematicAction


class IdleAction(KinematicAction):
    """Parametric idle breathing stance kinematic generator.

    Simulates a natural breathing idle stance characterized by:
    - Rhythmic vertical breathing amplitude (2-4px).
    - Subtle micro-sways of head, shoulders, and spine (< 5 deg).
    - Relaxed limb stance.
    - Seamless cyclic continuity (t=0 matches t=1).
    """

    action_type = ActionType.IDLE
    is_looping = True

    def __init__(
        self,
        breathing_amplitude: float = 1.5,
        sway_amplitude: float = 2.0,
    ):
        self.breathing_amplitude = breathing_amplitude
        self.sway_amplitude = sway_amplitude

    def get_pose(self, phase: float) -> PoseTransform:
        """Evaluate idle skeletal pose at normalized phase t in [0.0, 1.0]."""
        theta = 2.0 * math.pi * phase

        # Micro-sways
        head = self.sway_amplitude * math.sin(theta)
        neck = (self.sway_amplitude * 0.5) * math.sin(theta)
        torso = 1.5 * math.sin(theta)
        chest = 2.0 * math.sin(theta)
        root = 0.5 * math.sin(theta)

        left_shoulder = 3.0 * math.sin(theta)
        right_shoulder = -3.0 * math.sin(theta)
        left_elbow = 10.0 + 2.0 * math.sin(theta)
        right_elbow = 10.0 + 2.0 * math.sin(theta)
        left_hand = 2.0 * math.sin(theta)
        right_hand = -2.0 * math.sin(theta)

        left_hip = 0.5 * math.sin(theta)
        right_hip = -0.5 * math.sin(theta)
        left_knee = 2.0 + 1.0 * math.sin(theta)
        right_knee = 2.0 + 1.0 * math.sin(theta)
        left_foot = 0.0
        right_foot = 0.0

        # Vertical breathing displacement: peak-to-peak amplitude is 2 * breathing_amplitude = 3.0px
        dy = self.breathing_amplitude * math.sin(theta)
        dx = 0.5 * math.sin(theta)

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

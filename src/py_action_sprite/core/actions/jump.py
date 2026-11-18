"""Jump kinematic action implementation."""

import math
from typing import Dict

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.models import PoseTransform
from py_action_sprite.core.actions.base import KinematicAction


class JumpAction(KinematicAction):
    """Parametric jump kinematic generator.

    Simulates a full 4-stage athletic jumping trajectory:
    1. Anticipation Crouch (t in [0.0, 0.20)):
       - Character lowers root into deep squat (dy > 0), flexes knees, tilts forward.
    2. Upward Launch / Propulsion (t in [0.20, 0.50)):
       - Explosive vertical propulsion (dy < 0), legs straighten then tuck, arms swing up.
    3. Apex Flight / Hang (t in [0.50, 0.75)):
       - Peak elevation (maximum -dy), hang time, tucked legs, arms balanced.
    4. Landing & Cushion Recovery (t in [0.75, 1.0]):
       - Downward descent, ground impact compression (knees flex to absorb impact),
         smooth return to neutral standing rest.
    """

    action_type = ActionType.JUMP
    is_looping = False

    def __init__(
        self,
        apex_height: float = 50.0,
        crouch_depth: float = 14.0,
    ):
        self.apex_height = apex_height
        self.crouch_depth = crouch_depth

    def get_pose(self, phase: float) -> PoseTransform:
        """Evaluate jump skeletal pose at normalized phase t in [0.0, 1.0]."""
        # Clamp phase strictly
        t = max(0.0, min(1.0, float(phase)))

        # Default neutral joint positions
        root = 0.0
        pelvis = 0.0
        torso = 0.0
        chest = 0.0
        neck = 0.0
        head = 0.0
        left_shoulder = 0.0
        left_elbow = 10.0
        left_hand = 0.0
        right_shoulder = 0.0
        right_elbow = 10.0
        right_hand = 0.0
        left_hip = 0.0
        left_knee = 0.0
        left_foot = 0.0
        right_hip = 0.0
        right_knee = 0.0
        right_foot = 0.0
        dx = 0.0
        dy = 0.0

        if t < 0.20:
            # Stage 1: Anticipation crouch (0.0 <= t < 0.20)
            u = t / 0.20
            # Sine envelope reaches peak at u=0.5 (t=0.10)
            sin_u = math.sin(math.pi * u)

            dy = self.crouch_depth * sin_u
            torso = 12.0 * sin_u
            chest = 10.0 * sin_u
            head = -6.0 * sin_u
            neck = -4.0 * sin_u

            # Knees flex deeply into squat
            knee_flex = 35.0 * sin_u
            left_knee = knee_flex
            right_knee = knee_flex

            hip_flex = 15.0 * sin_u
            left_hip = hip_flex
            right_hip = hip_flex

            # Arms draw back in preparation for explosive leap
            arm_back = -22.0 * sin_u
            left_shoulder = arm_back
            right_shoulder = arm_back
            left_elbow = 25.0 * sin_u
            right_elbow = 25.0 * sin_u

        elif t < 0.50:
            # Stage 2: Upward Launch / Propulsion (0.20 <= t < 0.50)
            u = (t - 0.20) / 0.30

            # Rapid upward vertical elevation (dy goes negative)
            # Smooth ease-in thrust toward apex
            dy = -self.apex_height * math.sin(0.5 * math.pi * u)

            # Torso straightens
            torso = 8.0 * (1.0 - u)
            chest = 6.0 * (1.0 - u)

            # Knees transition from extension into tuck as body lifts
            if u < 0.3:
                knee_flex = 10.0 * (1.0 - u / 0.3)
            else:
                knee_flex = 35.0 * ((u - 0.3) / 0.7)
            left_knee = knee_flex
            right_knee = knee_flex

            # Arms swing upward for lift
            arm_up = 30.0 * math.sin(math.pi * u)
            left_shoulder = arm_up
            right_shoulder = arm_up

        elif t < 0.75:
            # Stage 3: Apex Flight / Hang (0.50 <= t < 0.75)
            u = (t - 0.50) / 0.25

            # Parabolic flight hang at maximum elevation
            dy = -self.apex_height - 3.0 * math.sin(math.pi * u)

            torso = -2.0
            head = 2.0

            # Legs drawn up / tucked under body
            left_knee = 35.0
            right_knee = 35.0
            left_hip = 25.0
            right_hip = 25.0

            # Arms spread out for balance
            left_shoulder = 15.0
            right_shoulder = 15.0
            left_elbow = 30.0
            right_elbow = 30.0

        else:
            # Stage 4: Landing & Cushion Recovery (0.75 <= t <= 1.0)
            u = (t - 0.75) / 0.25

            if u < 0.50:
                # Descending toward ground
                sub_u = u / 0.50
                dy = -self.apex_height * (1.0 - sub_u)
                left_knee = 35.0 * (1.0 - sub_u) + 25.0 * sub_u
                right_knee = left_knee
                torso = 5.0 * sub_u
                left_shoulder = 15.0 * (1.0 - sub_u)
                right_shoulder = left_shoulder
            else:
                # Impact cushion and recovery (0.875 <= t <= 1.0)
                sub_u = (u - 0.50) / 0.50
                # Cushion squat at start of impact, then spring back to stance
                impact_sin = math.sin(math.pi * sub_u)
                dy = 4.0 * impact_sin
                left_knee = 25.0 * (1.0 - sub_u)
                right_knee = left_knee
                torso = 8.0 * (1.0 - sub_u)
                chest = 6.0 * (1.0 - sub_u)
                left_shoulder = -10.0 * (1.0 - sub_u)
                right_shoulder = -10.0 * (1.0 - sub_u)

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

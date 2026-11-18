"""Volume-preserving squash and stretch physics engine (Feature 6.2)."""

import math
from typing import Optional, Tuple, Union

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.exceptions import KinematicError
from py_action_sprite.domain.models import PoseTransform, SquashStretchConfig


class SquashStretchEngine:
    """Physics engine computing secondary squash and stretch deformations.

    Enforces Disney's principle of squash and stretch while strictly preserving
    apparent character volume (sx * sy = 1.0).
    """

    def __init__(self, config: Optional[SquashStretchConfig] = None):
        """Initialize the squash and stretch physics engine.

        Args:
            config: Optional configuration model. Defaults to default SquashStretchConfig.
        """
        self.config = config or SquashStretchConfig()

    def compute_scale(
        self, action: Union[str, ActionType], phase: float
    ) -> Tuple[float, float]:
        """Compute instantaneous (sx, sy) scale factors at action phase t.

        Args:
            action: Target action type or name.
            phase: Normalized action phase t in [0.0, 1.0].

        Returns:
            Tuple of (sx, sy) scaling factors satisfying sx * sy = 1.0 (if volume preservation is enabled).

        Raises:
            KinematicError: If phase is not in [0.0, 1.0] or action is invalid.
        """
        if not (0.0 <= phase <= 1.0):
            raise KinematicError(
                f"Phase must be within [0.0, 1.0], got {phase}"
            )

        if not self.config.enabled:
            return (1.0, 1.0)

        action_type = ActionType.from_str(action)

        # Baseline vertical scale factor sy
        sy = 1.0

        if action_type == ActionType.JUMP:
            sy = self._jump_sy(phase)
        elif action_type == ActionType.RUN:
            sy = self._run_sy(phase)
        elif action_type == ActionType.WALK:
            sy = self._walk_sy(phase)
        elif action_type == ActionType.IDLE:
            sy = self._idle_sy(phase)
        elif action_type == ActionType.ATTACK:
            sy = self._attack_sy(phase)
        elif action_type == ActionType.HURT:
            sy = self._hurt_sy(phase)
        elif action_type == ActionType.DASH:
            sy = self._dash_sy(phase)

        # Apply configurable amplitude scaling relative to baseline delta
        delta = (sy - 1.0) * (self.config.amplitude / 0.15)
        sy = 1.0 + delta

        # Clamp vertical scale within allowed bounds
        sy = max(self.config.min_squash, min(self.config.max_stretch, sy))

        # Enforce volume preservation: sx * sy = 1.0
        if self.config.volume_preservation and sy > 0.0:
            sx = 1.0 / sy
            # Also clamp horizontal scale
            sx = max(self.config.min_squash, min(self.config.max_stretch, sx))
            # If sx was clamped, adjust sy back to strictly preserve volume if possible
            if sx != 1.0 / sy:
                sy = 1.0 / sx
        else:
            sx = 1.0

        return (sx, sy)

    def apply(
        self, pose: PoseTransform, action: Union[str, ActionType]
    ) -> PoseTransform:
        """Apply squash and stretch scale factors to a given PoseTransform.

        Args:
            pose: Original PoseTransform.
            action: Target action type or name.

        Returns:
            A new PoseTransform with modified scale property.
        """
        sx, sy = self.compute_scale(action, pose.phase)
        return PoseTransform(
            phase=pose.phase,
            joint_rotations=pose.joint_rotations,
            root_offset=pose.root_offset,
            scale=(sx, sy),
        )

    def _jump_sy(self, phase: float) -> float:
        """Jump squash and stretch curve (Feature 6.2):
        - Anticipation (0.0 <= t < 0.2): crouch compression sy = 0.88
        - Launch (0.2 <= t < 0.5): vertical stretch sy = 1.15
        - Apex (0.5 <= t < 0.75): neutral float sy = 1.02
        - Landing (0.75 <= t <= 1.0): ground impact cushion sy = 0.83
        """
        if phase < 0.20:
            # Anticipation crouch: reaches peak compression at t = 0.10
            progress = phase / 0.20
            compression = 0.12 * math.sin(math.pi * progress)
            return 1.0 - compression
        elif phase < 0.50:
            # Launch propulsion stretch: reaches peak elongation at t = 0.35
            progress = (phase - 0.20) / 0.30
            stretch = 0.15 * math.sin(math.pi * progress)
            return 1.0 + stretch
        elif phase < 0.75:
            # Apex float: subtle float stretch at t = 0.60
            progress = (phase - 0.50) / 0.25
            float_stretch = 0.02 * math.sin(math.pi * progress)
            return 1.0 + float_stretch
        else:
            # Landing impact cushion: reaches max impact compression at t = 0.85
            progress = (phase - 0.75) / 0.25
            cushion = 0.17 * math.sin(math.pi * progress)
            return 1.0 - cushion

    def _run_sy(self, phase: float) -> float:
        """Run stride compression: subtle 4% periodic vertical compression at foot-strike."""
        # Step impacts happen twice per 2-step cycle
        return 1.0 - 0.04 * (math.sin(2.0 * math.pi * phase) ** 2)

    def _walk_sy(self, phase: float) -> float:
        """Walk stride compression: subtle 2% periodic vertical compression."""
        return 1.0 - 0.02 * (math.sin(2.0 * math.pi * phase) ** 2)

    def _idle_sy(self, phase: float) -> float:
        """Idle breathing: subtle rhythmic vertical expansion (+-1.5%)."""
        return 1.0 + 0.015 * math.sin(2.0 * math.pi * phase)

    def _attack_sy(self, phase: float) -> float:
        """Attack kinematics: windup squash, explosive slash stretch, recovery."""
        if phase < 0.30:
            # Windup coil squash
            progress = phase / 0.30
            return 1.0 - 0.06 * math.sin(math.pi * progress)
        elif phase < 0.60:
            # Explosive slash elongation
            progress = (phase - 0.30) / 0.30
            return 1.0 + 0.08 * math.sin(math.pi * progress)
        else:
            return 1.0

    def _hurt_sy(self, phase: float) -> float:
        """Hurt reaction: sudden impact compression followed by recovery."""
        if phase < 0.50:
            progress = phase / 0.50
            return 1.0 - 0.12 * math.sin(math.pi * progress)
        return 1.0

    def _dash_sy(self, phase: float) -> float:
        """Dash sprint: aerodynamic horizontal elongation (sy < 1.0, sx > 1.0)."""
        return 0.92

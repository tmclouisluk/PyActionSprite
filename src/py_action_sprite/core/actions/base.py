"""Base interfaces, protocols, and abstract classes for kinematic character actions."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Protocol, Union, runtime_checkable

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.exceptions import KinematicError
from py_action_sprite.domain.models import PoseTransform


@runtime_checkable
class BaseKinematicAction(Protocol):
    """Protocol defining the kinematic action interface."""

    action_type: ActionType
    is_looping: bool

    def get_pose(self, phase: float) -> PoseTransform:
        """Evaluate character skeletal pose at a normalized phase t in [0, 1]."""
        ...

    def get_trajectory(
        self,
        number_of_frames: int,
        endpoint: Optional[bool] = None,
        squash_engine: Optional[Any] = None,
    ) -> List[PoseTransform]:
        """Sample a discrete trajectory of N animation frames."""
        ...


class KinematicAction(ABC, BaseKinematicAction):
    """Abstract base class for parametric kinematic actions."""

    action_type: ActionType
    is_looping: bool = True

    @abstractmethod
    def get_pose(self, phase: float) -> PoseTransform:
        """Evaluate character pose at normalized phase t in [0.0, 1.0]."""
        pass

    def get_trajectory(
        self,
        number_of_frames: int,
        endpoint: Optional[bool] = None,
        squash_engine: Optional[Any] = None,
    ) -> List[PoseTransform]:
        """Sample N discrete animation frames across the action timeline.

        Args:
            number_of_frames: Total number of frames N (must be >= 2).
            endpoint: Whether to include phase t=1.0 as the final sample.
                      Defaults to False (t_k = k / N) for standard frame sampling.
            squash_engine: Optional SquashStretchEngine to apply secondary physics scaling.

        Returns:
            List of PoseTransform instances of length N.

        Raises:
            KinematicError: If number_of_frames < 2.
        """
        if number_of_frames < 2:
            raise KinematicError(
                f"number_of_frames must be >= 2, got {number_of_frames}"
            )

        trajectory: List[PoseTransform] = []
        use_endpoint = endpoint if endpoint is not None else False

        for k in range(number_of_frames):
            if use_endpoint:
                phase = float(k) / float(number_of_frames - 1)
            else:
                phase = float(k) / float(number_of_frames)

            # Clamp phase strictly to [0.0, 1.0] to guard against floating-point jitter
            phase = max(0.0, min(1.0, phase))

            pose = self.get_pose(phase)

            # Clamp all joint rotation angles to [-180.0, 180.0]
            sanitized_rotations: Dict[str, float] = {}
            for joint_name, angle in pose.joint_rotations.items():
                clamped_angle = max(-180.0, min(180.0, float(angle)))
                sanitized_rotations[joint_name] = clamped_angle

            scale = pose.scale
            if squash_engine is not None:
                scale = squash_engine.compute_scale(self.action_type, phase)

            sanitized_pose = PoseTransform(
                phase=phase,
                joint_rotations=sanitized_rotations,
                root_offset=pose.root_offset,
                scale=scale,
            )
            trajectory.append(sanitized_pose)

        return trajectory

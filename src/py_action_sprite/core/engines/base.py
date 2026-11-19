"""Abstract base interfaces and protocols for animation generation backends."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.models import (
    Frame,
    PoseTransform,
    RigModel,
    SquashStretchConfig,
)
from py_action_sprite.core.actions.base import BaseKinematicAction


class IAnimationEngine(ABC):
    """Abstract interface defining the character animation generation engine contract."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Engine identifier (e.g. 'procedural', 'neural_tps')."""
        pass

    @abstractmethod
    def deform_mesh(
        self,
        rig: RigModel,
        pose: PoseTransform,
    ) -> np.ndarray:
        """Deform 2D character mesh vertices given a skeletal pose transform.

        Args:
            rig: RigModel containing skeleton keypoints, bones, mesh, and skinning weights.
            pose: PoseTransform specifying joint rotations, root offset, and scale.

        Returns:
            (V, 2) float32 array of deformed vertex coordinates.
        """
        pass

    @abstractmethod
    def render_frame(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        rig: RigModel,
        pose: PoseTransform,
        canvas_size: Optional[Tuple[int, int]] = None,
        frame_index: int = 0,
        duration_ms: float = 83.33,
    ) -> Frame:
        """Render a single deformed character animation frame.

        Args:
            image: Source character RGBA image.
            rig: RigModel containing skeleton and deformable mesh.
            pose: PoseTransform for the target frame.
            canvas_size: Optional (width, height) output canvas size.
            frame_index: Index of the frame in the sequence.
            duration_ms: Playback duration of this frame in milliseconds.

        Returns:
            Rendered Frame domain object.
        """
        pass

    @abstractmethod
    def render_animation(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        action: Union[ActionType, str, BaseKinematicAction],
        number_of_frames: int = 8,
        rig: Optional[RigModel] = None,
        canvas_size: Optional[Tuple[int, int]] = None,
        fps: int = 12,
        squash_stretch: bool = True,
        squash_config: Optional[SquashStretchConfig] = None,
    ) -> List[Frame]:
        """Generate a complete multi-frame animation sequence.

        Args:
            image: Source character image.
            action: Target action to generate.
            number_of_frames: Number of animation frames (N >= 2).
            rig: Optional pre-built RigModel. If None, built automatically.
            canvas_size: Optional uniform frame dimensions (w, h).
            fps: Frame rate for timing calculations.
            squash_stretch: Whether to apply secondary squash & stretch physics.
            squash_config: Optional custom squash/stretch configuration.

        Returns:
            List of Frame domain objects of length N.
        """
        pass

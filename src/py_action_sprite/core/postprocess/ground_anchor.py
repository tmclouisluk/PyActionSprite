"""Ground Anchor: Ground-contact baseline stabilization and foot jitter elimination (Feature 6.1).

Detects lowest dynamic contact keypoints on character silhouettes and anchors
the baseline to eliminate vertical foot flutter in game engines across cyclic
actions (run, walk) and airborne trajectories (jump).
"""

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple, Union
import numpy as np
from PIL import Image

from py_action_sprite.domain.enums import ActionType, AnchorMode
from py_action_sprite.domain.models import Frame


@dataclass
class StabilizationResult:
    """Result of ground-contact baseline stabilization on an animation frame."""

    image: Image.Image
    offset: Tuple[float, float]
    foot_contact: Tuple[float, float]
    ground_baseline: float
    frame: Optional[Frame] = None

    @property
    def offset_x(self) -> float:
        """Horizontal stabilization displacement."""
        return self.offset[0]

    @property
    def offset_y(self) -> float:
        """Vertical stabilization displacement."""
        return self.offset[1]

    def __iter__(self):
        """Enable tuple unpacking: image, offset = result."""
        return iter((self.image, self.offset))

    def __getitem__(self, idx: int) -> Any:
        """Enable index access: result[0] == image, result[1] == offset."""
        return (self.image, self.offset)[idx]


def detect_foot_contact(
    image: Union[Image.Image, np.ndarray, Frame],
    threshold: int = 5,
    lower_ratio: float = 0.3,
) -> Optional[Tuple[float, float]]:
    """Detect dynamic lowest ground-contact point (x_foot, y_foot) in lower silhouette.

    Scans the lower fraction (lower_ratio, default 30%) of the character silhouette
    to locate the lowest active alpha pixels and determines the contact anchor point.

    Args:
        image: Source image as PIL Image, numpy array, or Frame domain model.
        threshold: Alpha channel threshold (0-255) for filtering transparency.
        lower_ratio: Fraction of character height to scan from the bottom (e.g. 0.3 = 30%).

    Returns:
        (x_foot, y_foot) coordinates as floats, or None if no foreground detected.
    """
    if isinstance(image, Frame):
        raw_img = image.image
    else:
        raw_img = image

    if isinstance(raw_img, Image.Image):
        if raw_img.mode != "RGBA":
            raw_img = raw_img.convert("RGBA")
        alpha = np.array(raw_img.split()[-1])
    elif isinstance(raw_img, np.ndarray):
        if raw_img.ndim == 2:
            alpha = raw_img
        elif raw_img.ndim == 3 and raw_img.shape[2] == 4:
            alpha = raw_img[:, :, 3]
        elif raw_img.ndim == 3 and raw_img.shape[2] == 1:
            alpha = raw_img[:, :, 0]
        else:
            return None
    else:
        return None

    mask = alpha > threshold
    if not np.any(mask):
        return None

    y_indices, x_indices = np.nonzero(mask)
    y_min = int(y_indices.min())
    y_max = int(y_indices.max())

    height = y_max - y_min + 1
    scan_start_y = y_max - int(round(height * lower_ratio))

    lower_mask = (y_indices >= scan_start_y)
    if not np.any(lower_mask):
        lower_mask = np.ones_like(y_indices, dtype=bool)

    active_ys = y_indices[lower_mask]
    active_xs = x_indices[lower_mask]

    lowest_y = int(active_ys.max())
    foot_xs = active_xs[active_ys == lowest_y]

    x_foot = float(foot_xs.mean())
    y_foot = float(lowest_y)

    return (x_foot, y_foot)


class GroundAnchor:
    """Ground-contact baseline anchoring engine (Feature 6.1)."""

    def __init__(
        self,
        margin: int = 10,
        anchor_mode: AnchorMode = AnchorMode.GROUND_BASELINE,
        target_size: Optional[Tuple[int, int]] = None,
        threshold: int = 5,
        lower_ratio: float = 0.3,
    ):
        """Initialize GroundAnchor with stabilization parameters.

        Args:
            margin: Bottom margin distance (in pixels) from canvas floor.
            anchor_mode: Anchoring strategy (GROUND_BASELINE, CENTER_PIVOT, CUSTOM_OFFSET).
            target_size: Optional default target canvas dimensions (width, height).
            threshold: Alpha threshold for foreground detection.
            lower_ratio: Ratio of lower silhouette to scan for foot contact.
        """
        self.margin = margin
        self.anchor_mode = anchor_mode
        self.target_size = target_size
        self.threshold = threshold
        self.lower_ratio = lower_ratio

    def detect_foot_contact(
        self,
        image: Union[Image.Image, np.ndarray, Frame],
    ) -> Optional[Tuple[float, float]]:
        """Detect ground-contact point on given image or Frame."""
        return detect_foot_contact(
            image=image,
            threshold=self.threshold,
            lower_ratio=self.lower_ratio,
        )

    def compute_ground_offset(
        self,
        image: Union[Image.Image, np.ndarray, Frame],
        target_size: Optional[Tuple[int, int]] = None,
        action: Union[ActionType, str] = ActionType.RUN,
        phase: float = 0.0,
        elevation: Optional[float] = None,
        margin: Optional[int] = None,
        anchor_mode: Optional[Union[AnchorMode, str]] = None,
    ) -> Tuple[float, float]:
        """Compute (dx, dy) translation offset to anchor frame to ground baseline.

        Args:
            image: Source frame or image.
            target_size: Target canvas dimensions (width, height).
            action: Animation action type (e.g. ActionType.RUN, ActionType.JUMP).
            phase: Normalized action phase t in [0, 1].
            elevation: Optional explicit kinematic elevation (pixels above ground).
            margin: Bottom margin distance in pixels.
            anchor_mode: Anchoring mode override.

        Returns:
            (dx, dy) translation displacement tuple.
        """
        if isinstance(anchor_mode, AnchorMode):
            eff_mode = anchor_mode
        elif anchor_mode:
            eff_mode = AnchorMode.from_str(str(anchor_mode).split(".")[-1])
        else:
            eff_mode = self.anchor_mode

        if isinstance(action, ActionType):
            eff_action = action
        elif action:
            eff_action = ActionType.from_str(str(action).split(".")[-1])
        else:
            eff_action = ActionType.RUN
        eff_margin = margin if margin is not None else self.margin

        # Resolve image dimensions & alpha
        if isinstance(image, Frame):
            src_w, src_h = image.width, image.height
            raw_img = image.image
        elif isinstance(image, Image.Image):
            src_w, src_h = image.size
            raw_img = image
        elif isinstance(image, np.ndarray):
            src_h, src_w = image.shape[:2]
            raw_img = image
        else:
            return (0.0, 0.0)

        canvas_w, canvas_h = target_size or self.target_size or (src_w, src_h)
        y_ground = float(canvas_h - eff_margin)

        # Detect silhouette bounding box
        if isinstance(raw_img, Image.Image):
            alpha = np.array(raw_img.convert("RGBA").split()[-1])
        elif isinstance(raw_img, np.ndarray):
            alpha = raw_img[:, :, 3] if raw_img.ndim == 3 and raw_img.shape[2] == 4 else raw_img
        else:
            return (0.0, 0.0)

        mask = alpha > self.threshold
        if not np.any(mask):
            return (0.0, 0.0)

        y_indices, x_indices = np.nonzero(mask)
        x_min, x_max = float(x_indices.min()), float(x_indices.max())
        y_min, y_max = float(y_indices.min()), float(y_indices.max())
        x_center = (x_min + x_max) / 2.0
        y_center = (y_min + y_max) / 2.0

        if eff_mode == AnchorMode.CENTER_PIVOT:
            dx = float(canvas_w / 2.0 - x_center)
            dy = float(canvas_h / 2.0 - y_center)
            return (dx, dy)

        if eff_mode == AnchorMode.CUSTOM_OFFSET:
            return (0.0, 0.0)

        # AnchorMode.GROUND_BASELINE
        foot = self.detect_foot_contact(image)
        if foot is None:
            return (0.0, 0.0)

        x_foot, y_foot = foot
        dx = float(round(canvas_w / 2.0 - x_center))

        if eff_action == ActionType.JUMP:
            # Jump trajectory handling
            if elevation is not None:
                y_target = y_ground - float(elevation)
            elif phase < 0.2 or phase >= 0.8:
                # Anticipation (< 0.2) and Landing (>= 0.8) are firmly grounded
                y_target = y_ground
            else:
                # Airborne flight apex curve
                tau = (phase - 0.2) / 0.6
                h_apex = max(10.0, float(canvas_h) * 0.25)
                apex_elevation = h_apex * float(np.sin(np.pi * tau))
                y_target = y_ground - apex_elevation

            dy = float(y_target - y_foot)
        else:
            # Ground actions (RUN, WALK, IDLE, ATTACK, etc.)
            dy = float(y_ground - y_foot)

        return (dx, dy)

    def stabilize(
        self,
        frame: Union[Frame, Image.Image, np.ndarray],
        target_size: Optional[Tuple[int, int]] = None,
        action: Union[ActionType, str] = ActionType.RUN,
        phase: float = 0.0,
        elevation: Optional[float] = None,
        margin: Optional[int] = None,
        anchor_mode: Optional[Union[AnchorMode, str]] = None,
    ) -> StabilizationResult:
        """Stabilize character on canvas, anchoring contact point to eliminate flutter.

        Args:
            frame: Input Frame, PIL Image, or numpy array.
            target_size: Target canvas dimensions (width, height).
            action: Animation action type.
            phase: Action phase t in [0, 1].
            elevation: Optional elevation above ground.
            margin: Bottom margin.
            anchor_mode: Anchoring mode.

        Returns:
            StabilizationResult containing placed image, computed offset, and updated Frame.
        """
        eff_margin = margin if margin is not None else self.margin

        # Resolve PIL Image
        if isinstance(frame, Frame):
            pil_img = frame.to_pil()
            frame_model = frame
        elif isinstance(frame, Image.Image):
            pil_img = frame if frame.mode == "RGBA" else frame.convert("RGBA")
            frame_model = None
        elif isinstance(frame, np.ndarray):
            pil_img = Image.fromarray(frame, mode="RGBA")
            frame_model = None
        else:
            raise ValueError(f"Unsupported frame type: {type(frame).__name__}")

        canvas_w, canvas_h = target_size or self.target_size or pil_img.size
        y_ground = float(canvas_h - eff_margin)

        foot = self.detect_foot_contact(pil_img)
        foot_contact = foot if foot is not None else (canvas_w / 2.0, y_ground)

        offset = self.compute_ground_offset(
            image=pil_img,
            target_size=(canvas_w, canvas_h),
            action=action,
            phase=phase,
            elevation=elevation,
            margin=eff_margin,
            anchor_mode=anchor_mode,
        )

        # Place onto transparent canvas
        canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        dest_x = int(round(offset[0]))
        dest_y = int(round(offset[1]))
        canvas.alpha_composite(pil_img, dest=(dest_x, dest_y))

        out_frame: Optional[Frame] = None
        if frame_model is not None:
            out_frame = Frame(
                index=frame_model.index,
                image=canvas,
                bbox=(0, 0, canvas_w, canvas_h),
                anchor_offset=offset,
                timestamp=frame_model.timestamp,
                duration_ms=frame_model.duration_ms,
            )

        return StabilizationResult(
            image=canvas,
            offset=offset,
            foot_contact=foot_contact,
            ground_baseline=y_ground,
            frame=out_frame,
        )

    def stabilize_sequence(
        self,
        frames: List[Union[Frame, Image.Image, np.ndarray]],
        target_size: Optional[Tuple[int, int]] = None,
        action: Union[ActionType, str] = ActionType.RUN,
        margin: Optional[int] = None,
        anchor_mode: Optional[Union[AnchorMode, str]] = None,
    ) -> List[StabilizationResult]:
        """Stabilize an entire sequence of frames, ensuring consistent ground anchoring.

        Args:
            frames: Sequence of animation frames.
            target_size: Uniform canvas dimensions for each frame.
            action: Target animation action.
            margin: Bottom ground margin.
            anchor_mode: Anchoring mode.

        Returns:
            List of StabilizationResult objects for each frame.
        """
        results: List[StabilizationResult] = []
        n_frames = len(frames)

        for i, frame in enumerate(frames):
            phase = float(i) / float(max(1, n_frames))
            result = self.stabilize(
                frame=frame,
                target_size=target_size,
                action=action,
                phase=phase,
                margin=margin,
                anchor_mode=anchor_mode,
            )
            results.append(result)

        return results

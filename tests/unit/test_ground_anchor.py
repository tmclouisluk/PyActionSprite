"""Unit tests for GroundAnchor (Feature 6.1: Ground-Contact Baseline Anchoring)."""

from pathlib import Path
from typing import List, Tuple
import numpy as np
import pytest
from PIL import Image

from py_action_sprite.domain.enums import ActionType, AnchorMode
from py_action_sprite.domain.models import Frame
from py_action_sprite.core.postprocess.ground_anchor import (
    GroundAnchor,
    StabilizationResult,
    detect_foot_contact,
)


@pytest.fixture
def character_canvas_100x100() -> Image.Image:
    """Create a synthetic 100x100 RGBA image of a character.

    Character body:
        - Head/Torso: x in [40, 60], y in [20, 60]
        - Left leg: x in [42, 48], y in [60, 75]
        - Right leg (ground contact foot): x in [52, 58], y in [60, 85]
    Silhouette bounds:
        x_min = 40, x_max = 60, y_min = 20, y_max = 85
        Height = 66 px.
        Lower 30% scan region: y in [85 - 20, 85] = [65, 85].
        Lowest foot: y = 85, x in [52, 58]. Foot center x = 55.0.
    """
    img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    # Torso
    for y in range(20, 61):
        for x in range(40, 61):
            img.putpixel((x, y), (0, 128, 255, 255))
    # Left leg (higher, lifted)
    for y in range(61, 76):
        for x in range(42, 49):
            img.putpixel((x, y), (0, 128, 255, 255))
    # Right leg (lowest, ground contact foot)
    for y in range(61, 86):
        for x in range(52, 59):
            img.putpixel((x, y), (0, 128, 255, 255))
    return img


@pytest.fixture
def fox_image_path() -> Path:
    """Path to the benchmark fox character image."""
    return Path("examples/fox_after.png")


class TestGroundAnchorInitialization:
    """Tests for GroundAnchor initialization and configuration defaults."""

    def test_default_initialization(self):
        anchor = GroundAnchor()
        assert anchor.margin == 10
        assert anchor.anchor_mode == AnchorMode.GROUND_BASELINE
        assert anchor.threshold == 5
        assert anchor.lower_ratio == 0.3

    def test_custom_initialization(self):
        anchor = GroundAnchor(
            margin=15,
            anchor_mode=AnchorMode.CENTER_PIVOT,
            threshold=10,
            lower_ratio=0.35,
            target_size=(256, 256),
        )
        assert anchor.margin == 15
        assert anchor.anchor_mode == AnchorMode.CENTER_PIVOT
        assert anchor.threshold == 10
        assert anchor.lower_ratio == 0.35
        assert anchor.target_size == (256, 256)


class TestGroundAnchorFootDetection:
    """Tests for detect_foot_contact method."""

    def test_detect_foot_contact_synthetic(self, character_canvas_100x100: Image.Image):
        anchor = GroundAnchor()
        foot = anchor.detect_foot_contact(character_canvas_100x100)

        assert foot is not None
        x_foot, y_foot = foot
        assert y_foot == 85.0
        assert x_foot == 55.0  # Center of [52, 58]

    def test_detect_foot_contact_with_numpy_array(self, character_canvas_100x100: Image.Image):
        anchor = GroundAnchor()
        arr = np.array(character_canvas_100x100)
        foot = anchor.detect_foot_contact(arr)

        assert foot is not None
        assert foot[1] == 85.0
        assert foot[0] == 55.0

    def test_detect_foot_contact_with_frame(self, character_canvas_100x100: Image.Image):
        anchor = GroundAnchor()
        frame = Frame(index=0, image=character_canvas_100x100)
        foot = anchor.detect_foot_contact(frame)

        assert foot is not None
        assert foot == (55.0, 85.0)

    def test_detect_foot_contact_empty_image_returns_none(self):
        anchor = GroundAnchor()
        empty_img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        assert anchor.detect_foot_contact(empty_img) is None

    def test_detect_foot_contact_standalone_function(self, character_canvas_100x100: Image.Image):
        foot = detect_foot_contact(character_canvas_100x100)
        assert foot is not None
        assert foot == (55.0, 85.0)

    def test_detect_foot_contact_real_fox(self, fox_image_path: Path):
        fox_img = Image.open(fox_image_path)
        anchor = GroundAnchor()
        foot = anchor.detect_foot_contact(fox_img)

        assert foot is not None
        x_foot, y_foot = foot
        assert y_foot == 459.0
        assert 245.0 <= x_foot <= 248.0


class TestGroundAnchorOffsetComputation:
    """Tests for compute_ground_offset calculations."""

    def test_ground_baseline_offset_calculation(self, character_canvas_100x100: Image.Image):
        # Character foot is at y=85, center at x=50
        # Canvas: target_size=(100, 100), margin=10
        # Expected ground: Y_ground = 100 - 10 = 90
        # Expected dy = 90 - 85 = +5
        # Expected dx = 100/2 - 50 = 0
        anchor = GroundAnchor(margin=10)
        offset = anchor.compute_ground_offset(
            character_canvas_100x100,
            target_size=(100, 100),
            action=ActionType.RUN,
            anchor_mode=AnchorMode.GROUND_BASELINE,
        )

        assert offset == (0.0, 5.0)

    def test_ground_baseline_with_larger_canvas(self, character_canvas_100x100: Image.Image):
        # Canvas: (200, 200), margin=10
        # Y_ground = 200 - 10 = 190
        # Foot at y=85 -> dy = 190 - 85 = 105
        # Character center x: (40 + 60)/2 = 50. Target center = 100 -> dx = 50
        anchor = GroundAnchor(margin=10)
        offset = anchor.compute_ground_offset(
            character_canvas_100x100,
            target_size=(200, 200),
            action=ActionType.WALK,
            anchor_mode=AnchorMode.GROUND_BASELINE,
        )

        assert offset == (50.0, 105.0)

    def test_center_pivot_offset_calculation(self, character_canvas_100x100: Image.Image):
        # Character bounding box: x in [40, 60], y in [20, 85]
        # x_center = 50.0, y_center = (20 + 85) / 2 = 52.5
        # Target canvas: (100, 100) -> Center: (50, 50)
        # dx = 50 - 50.0 = 0.0
        # dy = 50 - 52.5 = -2.5
        anchor = GroundAnchor()
        offset = anchor.compute_ground_offset(
            character_canvas_100x100,
            target_size=(100, 100),
            anchor_mode=AnchorMode.CENTER_PIVOT,
        )

        assert offset == (0.0, -2.5)

    def test_jump_action_anticipation_phase(self, character_canvas_100x100: Image.Image):
        # Anticipation (phase = 0.1 < 0.2): Character is on ground, foot pinned to Y_ground
        anchor = GroundAnchor(margin=10)
        offset = anchor.compute_ground_offset(
            character_canvas_100x100,
            target_size=(100, 100),
            action=ActionType.JUMP,
            phase=0.1,
        )

        # Ground level is 90, foot is 85 -> dy = +5.0
        assert offset == (0.0, 5.0)

    def test_jump_action_apex_flight_phase(self, character_canvas_100x100: Image.Image):
        # Apex flight (phase = 0.5): Character should be elevated above Y_ground
        anchor = GroundAnchor(margin=10)
        offset = anchor.compute_ground_offset(
            character_canvas_100x100,
            target_size=(100, 100),
            action=ActionType.JUMP,
            phase=0.5,
        )

        # In flight phase, foot target is above Y_ground (lower y value),
        # so dy should be less than ground level dy (5.0)
        assert offset[1] < 5.0

    def test_jump_action_landing_phase(self, character_canvas_100x100: Image.Image):
        # Landing (phase = 0.9 >= 0.8): Character clamps firmly to Y_ground
        anchor = GroundAnchor(margin=10)
        offset = anchor.compute_ground_offset(
            character_canvas_100x100,
            target_size=(100, 100),
            action=ActionType.JUMP,
            phase=0.9,
        )

        assert offset == (0.0, 5.0)

    def test_jump_action_with_explicit_elevation(self, character_canvas_100x100: Image.Image):
        # Explicit elevation = 20 px above ground
        # Target foot y = 90 - 20 = 70. Current foot y = 85 -> dy = 70 - 85 = -15
        anchor = GroundAnchor(margin=10)
        offset = anchor.compute_ground_offset(
            character_canvas_100x100,
            target_size=(100, 100),
            action=ActionType.JUMP,
            phase=0.5,
            elevation=20.0,
        )

        assert offset == (0.0, -15.0)


class TestGroundAnchorStabilize:
    """Tests for GroundAnchor.stabilize method."""

    def test_stabilize_returns_stabilization_result(self, character_canvas_100x100: Image.Image):
        anchor = GroundAnchor(margin=10)
        result = anchor.stabilize(
            character_canvas_100x100,
            target_size=(100, 100),
            action=ActionType.RUN,
        )

        assert isinstance(result, StabilizationResult)
        assert isinstance(result.image, Image.Image)
        assert result.image.size == (100, 100)
        assert result.offset == (0.0, 5.0)
        assert result.foot_contact == (55.0, 85.0)
        assert result.ground_baseline == 90.0

    def test_stabilize_tuple_unpacking(self, character_canvas_100x100: Image.Image):
        anchor = GroundAnchor(margin=10)
        img, offset = anchor.stabilize(character_canvas_100x100, target_size=(100, 100))

        assert isinstance(img, Image.Image)
        assert offset == (0.0, 5.0)

    def test_stabilize_places_foot_at_ground_baseline(self, character_canvas_100x100: Image.Image):
        anchor = GroundAnchor(margin=10)
        result = anchor.stabilize(
            character_canvas_100x100,
            target_size=(100, 100),
            action=ActionType.RUN,
        )

        # Inspect the stabilized image: the lowest pixel with alpha > 0 should be at y = 90
        stabilized_arr = np.array(result.image)
        alpha = stabilized_arr[:, :, 3]
        ys, _ = np.nonzero(alpha > 5)

        assert ys.max() == 90

    def test_stabilize_with_frame_updates_frame_anchor_offset(
        self, character_canvas_100x100: Image.Image
    ):
        anchor = GroundAnchor(margin=10)
        frame = Frame(index=2, image=character_canvas_100x100, duration_ms=83.33)

        result = anchor.stabilize(frame, target_size=(100, 100), action=ActionType.RUN)

        assert result.frame is not None
        assert isinstance(result.frame, Frame)
        assert result.frame.index == 2
        assert result.frame.duration_ms == 83.33
        assert result.frame.anchor_offset == (0.0, 5.0)

    def test_stabilize_transparent_image_graceful_fallback(self):
        anchor = GroundAnchor(margin=10)
        empty_img = Image.new("RGBA", (50, 50), (0, 0, 0, 0))
        result = anchor.stabilize(empty_img, target_size=(50, 50))

        assert result.offset == (0.0, 0.0)
        assert result.image.size == (50, 50)


class TestGroundAnchorSequenceStabilization:
    """Tests for sequence-level stabilization (eliminating foot flutter across frames)."""

    def test_stabilize_sequence_eliminates_foot_flutter(self):
        """Create 4 frames where foot height varies between y=80 and y=86.

        After stabilization, every frame's lowest foot must touch exactly Y_ground = 90.
        """
        frames: List[Frame] = []
        foot_y_positions = [80, 85, 86, 82]

        for i, foot_y in enumerate(foot_y_positions):
            img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
            # Torso: y in [20, 60]
            for y in range(20, 61):
                for x in range(40, 61):
                    img.putpixel((x, y), (255, 100, 0, 255))
            # Foot: y in [61, foot_y]
            for y in range(61, foot_y + 1):
                for x in range(48, 53):
                    img.putpixel((x, y), (255, 100, 0, 255))

            frames.append(Frame(index=i, image=img))

        anchor = GroundAnchor(margin=10)
        stabilized_results = anchor.stabilize_sequence(
            frames, target_size=(100, 100), action=ActionType.RUN
        )

        assert len(stabilized_results) == 4

        # Verify that across all 4 frames, the foot is pinned to y = 90
        for i, res in enumerate(stabilized_results):
            arr = np.array(res.image)
            alpha = arr[:, :, 3]
            ys, _ = np.nonzero(alpha > 5)
            assert ys.max() == 90, f"Frame {i} foot y was {ys.max()}, expected 90"
            assert res.frame is not None
            assert res.frame.anchor_offset[1] == 90 - foot_y_positions[i]

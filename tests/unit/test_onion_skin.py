"""Unit tests for OnionSkinRenderer (Phase 10 / Feature 6.5: Interactive Onion-Skinning)."""

from pathlib import Path
from typing import List
import numpy as np
import pytest
from PIL import Image

from py_action_sprite.domain.enums import ActionType, AtlasLayout
from py_action_sprite.domain.exceptions import ConfigurationError
from py_action_sprite.domain.models import Frame, SpriteAtlas
from py_action_sprite.core.postprocess.onion_skin import (
    CYAN_BLUE_MATRIX,
    RED_ORANGE_MATRIX,
    OnionSkinRenderer,
)


@pytest.fixture
def synthetic_3frames_100x100() -> List[Frame]:
    """Create a sequence of 3 synthetic 100x100 RGBA frames simulating horizontal motion.

    - Frame 0: Solid white box on the left: x in [10, 30], y in [30, 70]
    - Frame 1: Solid white box in center:   x in [40, 60], y in [30, 70]
    - Frame 2: Solid white box on the right: x in [70, 90], y in [30, 70]
    """
    frames = []
    positions = [(10, 30), (40, 60), (70, 90)]
    for i, (x_min, x_max) in enumerate(positions):
        img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
        for y in range(30, 71):
            for x in range(x_min, x_max + 1):
                img.putpixel((x, y), (255, 255, 255, 255))
        frames.append(
            Frame(
                index=i,
                image=img,
                bbox=(x_min, 30, x_max - x_min + 1, 41),
                timestamp=i * 0.1,
                duration_ms=100.0,
            )
        )
    return frames


@pytest.fixture
def synthetic_pil_frames(synthetic_3frames_100x100: List[Frame]) -> List[Image.Image]:
    """Return synthetic frames as list of PIL Images."""
    return [f.image for f in synthetic_3frames_100x100]


# ============================================================================
# 1. Initialization & Configuration Tests
# ============================================================================

class TestOnionSkinInitialization:
    """Test OnionSkinRenderer initialization and parameter defaults."""

    def test_default_initialization(self):
        renderer = OnionSkinRenderer()
        assert renderer.prev_opacity == pytest.approx(0.35, abs=1e-3)
        assert renderer.curr_opacity == pytest.approx(1.0, abs=1e-3)
        assert renderer.next_opacity == pytest.approx(0.35, abs=1e-3)
        assert renderer.blend_mode in ("over", "direct")
        assert renderer.prev_matrix is not None
        assert renderer.next_matrix is not None

    def test_custom_initialization(self):
        custom_red = np.eye(3, dtype=np.float32)
        custom_blue = np.eye(3, dtype=np.float32)
        renderer = OnionSkinRenderer(
            prev_opacity=0.4,
            curr_opacity=0.9,
            next_opacity=0.3,
            prev_matrix=custom_red,
            next_matrix=custom_blue,
            blend_mode="direct",
        )
        assert renderer.prev_opacity == pytest.approx(0.4)
        assert renderer.curr_opacity == pytest.approx(0.9)
        assert renderer.next_opacity == pytest.approx(0.3)
        assert renderer.blend_mode == "direct"
        assert np.array_equal(renderer.prev_matrix, custom_red)
        assert np.array_equal(renderer.next_matrix, custom_blue)

    def test_invalid_opacity_raises_error(self):
        with pytest.raises(ConfigurationError):
            OnionSkinRenderer(prev_opacity=-0.1)
        with pytest.raises(ConfigurationError):
            OnionSkinRenderer(prev_opacity=1.5)
        with pytest.raises(ConfigurationError):
            OnionSkinRenderer(curr_opacity=-0.5)
        with pytest.raises(ConfigurationError):
            OnionSkinRenderer(next_opacity=2.0)

    def test_invalid_blend_mode_raises_error(self):
        with pytest.raises(ConfigurationError):
            OnionSkinRenderer(blend_mode="invalid_mode")


# ============================================================================
# 2. Color Matrix & Tinting Tests
# ============================================================================

class TestOnionSkinMatrices:
    """Test color matrices RED_ORANGE_MATRIX and CYAN_BLUE_MATRIX."""

    def test_red_orange_matrix_dimensions_and_properties(self):
        assert RED_ORANGE_MATRIX.shape == (3, 3)
        assert np.all(RED_ORANGE_MATRIX >= 0.0)
        # Red row (index 0) must be dominant
        assert RED_ORANGE_MATRIX[0, 0] > RED_ORANGE_MATRIX[2, 0]
        # Blue channel (index 2) must be zero or minimal
        assert np.all(RED_ORANGE_MATRIX[2, :] <= 0.05)

    def test_cyan_blue_matrix_dimensions_and_properties(self):
        assert CYAN_BLUE_MATRIX.shape == (3, 3)
        assert np.all(CYAN_BLUE_MATRIX >= 0.0)
        # Blue channel (index 2) and Green channel (index 1) must be dominant over Red
        assert np.all(CYAN_BLUE_MATRIX[0, :] <= 0.05)
        assert CYAN_BLUE_MATRIX[2, 2] > CYAN_BLUE_MATRIX[0, 2]

    def test_tint_white_pixel(self):
        renderer = OnionSkinRenderer()
        # White pixel [255, 255, 255]
        white_rgb = np.array([[[255, 255, 255]]], dtype=np.uint8)

        red_tint = renderer.apply_tint(white_rgb, renderer.prev_matrix)
        assert red_tint.shape == (1, 1, 3)
        r, g, b = red_tint[0, 0]
        assert r > 200, f"Expected high red value, got {r}"
        assert g > 50, f"Expected orange green component, got {g}"
        assert b < 30, f"Expected minimal blue component, got {b}"
        assert r > g > b, f"Expected Red > Green > Blue for Red/Orange, got {r}, {g}, {b}"

        blue_tint = renderer.apply_tint(white_rgb, renderer.next_matrix)
        assert blue_tint.shape == (1, 1, 3)
        br, bg, bb = blue_tint[0, 0]
        assert br < 30, f"Expected minimal red component, got {br}"
        assert bg > 100, f"Expected cyan green component, got {bg}"
        assert bb > 180, f"Expected dominant blue component, got {bb}"
        assert bb >= bg > br, f"Expected Blue >= Green > Red for Cyan/Blue, got {br}, {bg}, {bb}"


# ============================================================================
# 3. 3-Tier Compositing & Blending Tests
# ============================================================================

class TestOnionSkinCompositing:
    """Test 3-tier compositing for current, previous, and next frames."""

    def test_render_composite_middle_frame(self, synthetic_3frames_100x100: List[Frame]):
        renderer = OnionSkinRenderer()
        composite = renderer.render_composite(synthetic_3frames_100x100, current_index=1)

        assert isinstance(composite, Image.Image)
        assert composite.mode == "RGBA"
        assert composite.size == (100, 100)

        comp_arr = np.array(composite)

        # Region 1: Previous frame box (x in [15, 25], y = 50)
        # Should have previous frame tint (Red/Orange) and ~35% opacity (around 89/255)
        prev_pixel = comp_arr[50, 20]
        assert prev_pixel[3] > 0, "Previous frame ghost should have non-zero alpha"
        assert prev_pixel[3] == pytest.approx(int(255 * 0.35), abs=15)
        assert prev_pixel[0] > prev_pixel[2], "Previous frame ghost should be tinted red/orange"

        # Region 2: Current frame box (x in [45, 55], y = 50)
        # Should be full white at 100% opacity
        curr_pixel = comp_arr[50, 50]
        assert curr_pixel[3] == 255, "Current frame should be 100% opaque"
        assert curr_pixel[0] == 255 and curr_pixel[1] == 255 and curr_pixel[2] == 255

        # Region 3: Next frame box (x in [75, 85], y = 50)
        # Should have next frame tint (Cyan/Blue) and ~35% opacity
        next_pixel = comp_arr[50, 80]
        assert next_pixel[3] > 0, "Next frame ghost should have non-zero alpha"
        assert next_pixel[3] == pytest.approx(int(255 * 0.35), abs=15)
        assert next_pixel[2] > next_pixel[0], "Next frame ghost should be tinted cyan/blue"

    def test_render_composite_direct_blend_mode(self, synthetic_3frames_100x100: List[Frame]):
        renderer = OnionSkinRenderer(blend_mode="direct")
        composite = renderer.render_composite(synthetic_3frames_100x100, current_index=1)

        assert isinstance(composite, Image.Image)
        comp_arr = np.array(composite)
        # Current box center
        assert comp_arr[50, 50, 3] == 255
        # Ghost regions
        assert comp_arr[50, 20, 3] > 0
        assert comp_arr[50, 80, 3] > 0


# ============================================================================
# 4. Looping & Non-Looping Boundary Tests
# ============================================================================

class TestOnionSkinBoundaries:
    """Test boundary condition handling for looping and non-looping animations."""

    def test_looping_first_frame(self, synthetic_3frames_100x100: List[Frame]):
        renderer = OnionSkinRenderer()
        # In a 3-frame loop at index 0:
        # Previous frame wraps around to frame 2 (box at right)
        # Current frame is frame 0 (box at left)
        # Next frame is frame 1 (box in center)
        composite = renderer.render_composite(synthetic_3frames_100x100, current_index=0, loop=True)
        comp_arr = np.array(composite)

        # Current frame at left (x=20) must be 100% white
        assert comp_arr[50, 20, 3] == 255
        assert comp_arr[50, 20, 0] == 255

        # Wrapped previous frame at right (x=80) should be tinted red/orange
        assert comp_arr[50, 80, 3] == pytest.approx(int(255 * 0.35), abs=15)
        assert comp_arr[50, 80, 0] > comp_arr[50, 80, 2]

        # Next frame in center (x=50) should be tinted cyan/blue
        assert comp_arr[50, 50, 3] == pytest.approx(int(255 * 0.35), abs=15)
        assert comp_arr[50, 50, 2] > comp_arr[50, 50, 0]

    def test_looping_last_frame(self, synthetic_3frames_100x100: List[Frame]):
        renderer = OnionSkinRenderer()
        # In a 3-frame loop at index 2:
        # Previous frame is frame 1 (box in center)
        # Current frame is frame 2 (box at right)
        # Next frame wraps around to frame 0 (box at left)
        composite = renderer.render_composite(synthetic_3frames_100x100, current_index=2, loop=True)
        comp_arr = np.array(composite)

        # Current frame at right (x=80) is 100% white
        assert comp_arr[50, 80, 3] == 255

        # Previous frame at center (x=50) is red/orange
        assert comp_arr[50, 50, 0] > comp_arr[50, 50, 2]

        # Wrapped next frame at left (x=20) is cyan/blue
        assert comp_arr[50, 20, 2] > comp_arr[50, 20, 0]

    def test_non_looping_first_frame_omits_previous(self, synthetic_3frames_100x100: List[Frame]):
        renderer = OnionSkinRenderer()
        # At index 0 with loop=False: No previous frame
        composite = renderer.render_composite(synthetic_3frames_100x100, current_index=0, loop=False)
        comp_arr = np.array(composite)

        # Current frame at left (x=20) is 100% white
        assert comp_arr[50, 20, 3] == 255

        # Right region (x=80, where frame 2 would be if looped) is transparent
        assert comp_arr[50, 80, 3] == 0

        # Center (next frame) is present and cyan/blue
        assert comp_arr[50, 50, 3] > 0
        assert comp_arr[50, 50, 2] > comp_arr[50, 50, 0]

    def test_non_looping_last_frame_omits_next(self, synthetic_3frames_100x100: List[Frame]):
        renderer = OnionSkinRenderer()
        # At index 2 with loop=False: No next frame
        composite = renderer.render_composite(synthetic_3frames_100x100, current_index=2, loop=False)
        comp_arr = np.array(composite)

        # Current frame at right (x=80) is 100% white
        assert comp_arr[50, 80, 3] == 255

        # Left region (x=20, where frame 0 would be if looped) is transparent
        assert comp_arr[50, 20, 3] == 0

        # Center (previous frame) is present and red/orange
        assert comp_arr[50, 50, 3] > 0
        assert comp_arr[50, 50, 0] > comp_arr[50, 50, 2]


# ============================================================================
# 5. Input Flexibility & Sequence Tests
# ============================================================================

class TestOnionSkinInputFlexibility:
    """Test renderer handles PIL Images, numpy arrays, and SpriteAtlas."""

    def test_accepts_pil_images(self, synthetic_pil_frames: List[Image.Image]):
        renderer = OnionSkinRenderer()
        composite = renderer.render_composite(synthetic_pil_frames, current_index=1)
        assert isinstance(composite, Image.Image)
        assert composite.size == (100, 100)

    def test_accepts_numpy_arrays(self, synthetic_pil_frames: List[Image.Image]):
        renderer = OnionSkinRenderer()
        np_frames = [np.array(img) for img in synthetic_pil_frames]
        composite = renderer.render_composite(np_frames, current_index=1)
        assert isinstance(composite, Image.Image)
        assert composite.size == (100, 100)

    def test_accepts_sprite_atlas(self, synthetic_3frames_100x100: List[Frame]):
        renderer = OnionSkinRenderer()
        atlas = SpriteAtlas(
            image=Image.new("RGBA", (300, 100)),
            frames=synthetic_3frames_100x100,
            layout=AtlasLayout.HORIZONTAL_STRIP,
            fps=12,
            size=(300, 100),
        )
        composite = renderer.render_composite(atlas, current_index=1)
        assert isinstance(composite, Image.Image)
        assert composite.size == (100, 100)

    def test_render_sequence(self, synthetic_3frames_100x100: List[Frame]):
        renderer = OnionSkinRenderer()
        composites = renderer.render_sequence(synthetic_3frames_100x100, loop=True)
        assert len(composites) == 3
        for comp in composites:
            assert isinstance(comp, Image.Image)
            assert comp.mode == "RGBA"
            assert comp.size == (100, 100)


# ============================================================================
# 6. Error Handling Tests
# ============================================================================

class TestOnionSkinErrorHandling:
    """Test error handling for empty sequences and invalid indices."""

    def test_empty_sequence_raises_error(self):
        renderer = OnionSkinRenderer()
        with pytest.raises(ConfigurationError):
            renderer.render_composite([], current_index=0)

    def test_index_out_of_bounds_raises_error(self, synthetic_3frames_100x100: List[Frame]):
        renderer = OnionSkinRenderer()
        with pytest.raises(IndexError):
            renderer.render_composite(synthetic_3frames_100x100, current_index=5)
        with pytest.raises(IndexError):
            renderer.render_composite(synthetic_3frames_100x100, current_index=-5)

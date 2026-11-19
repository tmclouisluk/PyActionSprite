"""Unit tests for Phase 6: Multi-Layout Atlas Packer & Exporter (Feature 6.3)."""

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest
from PIL import Image

from py_action_sprite.core.packer.atlas_packer import (
    AnimatedPreviewGenerator,
    AtlasPacker,
    ISpritePacker,
)
from py_action_sprite.domain.enums import AtlasLayout
from py_action_sprite.domain.exceptions import AtlasPackError
from py_action_sprite.domain.models import Frame, SpriteAtlas


# ---------------------------------------------------------------------------
# Test Helpers & Fixtures
# ---------------------------------------------------------------------------

def create_solid_frame(
    index: int,
    size: Tuple[int, int] = (32, 48),
    color: Tuple[int, int, int, int] = (255, 0, 0, 255),
    marker_pos: Tuple[int, int] = (5, 5),
    marker_color: Tuple[int, int, int, int] = (0, 255, 255, 255),
    duration_ms: float = 83.33,
) -> Frame:
    """Create a synthetic test Frame with a solid color and unique marker pixel."""
    w, h = size
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[:, :] = color
    mx, my = marker_pos
    if 0 <= mx < w and 0 <= my < h:
        arr[my, mx] = marker_color
    return Frame(
        index=index,
        image=arr,
        duration_ms=duration_ms,
        anchor_offset=(0.0, 0.0),
    )


def create_frame_sequence(
    count: int,
    size: Tuple[int, int] = (32, 48),
) -> List[Frame]:
    """Create a sequence of N frames, each with a distinct color."""
    frames = []
    for i in range(count):
        # Distinct color per frame for placement verification
        r = (i * 37) % 256
        g = (i * 73) % 256
        b = (i * 109) % 256
        # Distinct marker pixel at (i + 2, 2)
        frames.append(
            create_solid_frame(
                index=i,
                size=size,
                color=(r, g, b, 255),
                marker_pos=(i + 2, 2),
                marker_color=(255, 255, 255, 255),
            )
        )
    return frames


# ---------------------------------------------------------------------------
# 1. Interface & Architecture Conformance
# ---------------------------------------------------------------------------

class TestAtlasPackerArchitecture:
    """Tests verifying architecture boundaries and ISpritePacker interface."""

    def test_atlas_packer_implements_interface(self):
        packer = AtlasPacker()
        assert isinstance(packer, ISpritePacker)

    def test_animated_preview_generator_instantiation(self):
        generator = AnimatedPreviewGenerator()
        assert generator is not None


# ---------------------------------------------------------------------------
# 2. Horizontal Strip Layout Tests (4, 6, 8, 12 frames)
# ---------------------------------------------------------------------------

class TestHorizontalStripLayout:
    """Tests for HORIZONTAL_STRIP layout: single row (N * W, H)."""

    @pytest.mark.parametrize("frame_count", [4, 6, 8, 12])
    def test_horizontal_strip_canvas_dimensions(self, frame_count):
        w, h = 32, 48
        frames = create_frame_sequence(frame_count, size=(w, h))
        packer = AtlasPacker()

        atlas = packer.pack(frames, layout=AtlasLayout.HORIZONTAL_STRIP)

        assert isinstance(atlas, SpriteAtlas)
        assert atlas.layout == AtlasLayout.HORIZONTAL_STRIP
        assert atlas.total_frames == frame_count
        assert atlas.width == frame_count * w
        assert atlas.height == h
        assert atlas.size == (frame_count * w, h)

    @pytest.mark.parametrize("frame_count", [4, 6, 8, 12])
    def test_horizontal_strip_pixel_placement(self, frame_count):
        w, h = 32, 48
        frames = create_frame_sequence(frame_count, size=(w, h))
        packer = AtlasPacker()

        atlas = packer.pack(frames, layout=AtlasLayout.HORIZONTAL_STRIP)
        atlas_arr = atlas.to_numpy()

        for i, frame in enumerate(atlas.frames):
            # Verify frame bounding box
            expected_x = i * w
            expected_y = 0
            assert frame.bbox == (expected_x, expected_y, w, h)

            # Verify marker pixel position in atlas
            mx, my = i + 2, 2
            atlas_mx = expected_x + mx
            atlas_my = expected_y + my
            np.testing.assert_array_equal(
                atlas_arr[atlas_my, atlas_mx],
                [255, 255, 255, 255],
                err_msg=f"Frame {i} marker pixel misplaced in horizontal strip",
            )

            # Verify solid background color matches
            np.testing.assert_array_equal(
                atlas_arr[expected_y + 10, expected_x + 10],
                frame.to_numpy()[10, 10],
                err_msg=f"Frame {i} body pixel misplaced in horizontal strip",
            )


# ---------------------------------------------------------------------------
# 3. Vertical Strip Layout Tests (4, 6, 8, 12 frames)
# ---------------------------------------------------------------------------

class TestVerticalStripLayout:
    """Tests for VERTICAL_STRIP layout: single column (W, N * H)."""

    @pytest.mark.parametrize("frame_count", [4, 6, 8, 12])
    def test_vertical_strip_canvas_dimensions(self, frame_count):
        w, h = 32, 48
        frames = create_frame_sequence(frame_count, size=(w, h))
        packer = AtlasPacker()

        atlas = packer.pack(frames, layout=AtlasLayout.VERTICAL_STRIP)

        assert isinstance(atlas, SpriteAtlas)
        assert atlas.layout == AtlasLayout.VERTICAL_STRIP
        assert atlas.total_frames == frame_count
        assert atlas.width == w
        assert atlas.height == frame_count * h
        assert atlas.size == (w, frame_count * h)

    @pytest.mark.parametrize("frame_count", [4, 6, 8, 12])
    def test_vertical_strip_pixel_placement(self, frame_count):
        w, h = 32, 48
        frames = create_frame_sequence(frame_count, size=(w, h))
        packer = AtlasPacker()

        atlas = packer.pack(frames, layout=AtlasLayout.VERTICAL_STRIP)
        atlas_arr = atlas.to_numpy()

        for i, frame in enumerate(atlas.frames):
            expected_x = 0
            expected_y = i * h
            assert frame.bbox == (expected_x, expected_y, w, h)

            mx, my = i + 2, 2
            atlas_mx = expected_x + mx
            atlas_my = expected_y + my
            np.testing.assert_array_equal(
                atlas_arr[atlas_my, atlas_mx],
                [255, 255, 255, 255],
                err_msg=f"Frame {i} marker pixel misplaced in vertical strip",
            )


# ---------------------------------------------------------------------------
# 4. Grid Matrix Layout Tests (4, 6, 8, 12 frames)
# ---------------------------------------------------------------------------

class TestGridMatrixLayout:
    """Tests for GRID_MATRIX layout: C x R grid with C = ceil(sqrt(N)), R = ceil(N/C)."""

    @pytest.mark.parametrize(
        "frame_count,expected_cols,expected_rows",
        [
            (4, 2, 2),
            (6, 3, 2),
            (8, 3, 3),
            (12, 4, 3),
        ],
    )
    def test_grid_matrix_canvas_dimensions_default(
        self, frame_count, expected_cols, expected_rows
    ):
        w, h = 32, 48
        frames = create_frame_sequence(frame_count, size=(w, h))
        packer = AtlasPacker()

        atlas = packer.pack(frames, layout=AtlasLayout.GRID_MATRIX)

        assert atlas.width == expected_cols * w
        assert atlas.height == expected_rows * h
        assert atlas.size == (expected_cols * w, expected_rows * h)
        assert atlas.total_frames == frame_count

    def test_grid_matrix_custom_columns(self):
        """Test custom columns override (e.g. 4 cols x 2 rows for 8 frames)."""
        w, h = 32, 48
        frames = create_frame_sequence(8, size=(w, h))
        packer = AtlasPacker()

        atlas = packer.pack(frames, layout=AtlasLayout.GRID_MATRIX, columns=4)

        assert atlas.width == 4 * w
        assert atlas.height == 2 * h
        assert atlas.size == (4 * w, 2 * h)

    @pytest.mark.parametrize("frame_count", [4, 6, 8, 12])
    def test_grid_matrix_pixel_placement(self, frame_count):
        w, h = 32, 48
        frames = create_frame_sequence(frame_count, size=(w, h))
        packer = AtlasPacker()

        atlas = packer.pack(frames, layout=AtlasLayout.GRID_MATRIX)
        atlas_arr = atlas.to_numpy()

        cols = math.ceil(math.sqrt(frame_count))

        for i, frame in enumerate(atlas.frames):
            col = i % cols
            row = i // cols
            expected_x = col * w
            expected_y = row * h
            assert frame.bbox == (expected_x, expected_y, w, h)

            mx, my = i + 2, 2
            atlas_mx = expected_x + mx
            atlas_my = expected_y + my
            np.testing.assert_array_equal(
                atlas_arr[atlas_my, atlas_mx],
                [255, 255, 255, 255],
                err_msg=f"Frame {i} marker pixel misplaced in grid matrix",
            )

    def test_grid_matrix_empty_cells_are_transparent(self):
        """For N=8 with a 3x3 grid, slot (col=2, row=2) must be fully transparent RGBA 0."""
        w, h = 32, 48
        frames = create_frame_sequence(8, size=(w, h))
        packer = AtlasPacker()

        atlas = packer.pack(frames, layout=AtlasLayout.GRID_MATRIX)
        atlas_arr = atlas.to_numpy()

        # Slot 8 (index 8: 9th cell at col=2, row=2) is empty
        empty_x = 2 * w
        empty_y = 2 * h
        empty_cell = atlas_arr[empty_y : empty_y + h, empty_x : empty_x + w]
        assert np.all(empty_cell == 0), "Empty grid cell must be fully transparent RGBA 0"


# ---------------------------------------------------------------------------
# 5. Individual Frames Layout Tests
# ---------------------------------------------------------------------------

class TestIndividualFramesLayout:
    """Tests for INDIVIDUAL_FRAMES layout: separate frame images and files."""

    def test_individual_frames_pack_returns_valid_atlas(self):
        frames = create_frame_sequence(6, size=(32, 48))
        packer = AtlasPacker()

        atlas = packer.pack(frames, layout=AtlasLayout.INDIVIDUAL_FRAMES)

        assert atlas.total_frames == 6
        assert atlas.layout == AtlasLayout.INDIVIDUAL_FRAMES
        for i, f in enumerate(atlas.frames):
            assert f.bbox == (0, 0, 32, 48)

    def test_export_individual_frames_to_disk(self, tmp_path):
        frames = create_frame_sequence(6, size=(32, 48))
        packer = AtlasPacker()

        out_dir = tmp_path / "frames_out"
        exported_paths = packer.export_individual_frames(frames, output_dir=out_dir)

        assert len(exported_paths) == 6
        for i, path in enumerate(exported_paths):
            assert path.exists()
            assert path.name == f"frame_{i:03d}.png"
            img = Image.open(path)
            assert img.mode == "RGBA"
            assert img.size == (32, 48)

    def test_custom_prefix_and_extension(self, tmp_path):
        frames = create_frame_sequence(4, size=(24, 24))
        packer = AtlasPacker()

        out_dir = tmp_path / "custom_frames"
        paths = packer.export_individual_frames(
            frames, output_dir=out_dir, prefix="fox_run_", extension="png"
        )

        assert len(paths) == 4
        assert paths[0].name == "fox_run_000.png"
        assert paths[3].name == "fox_run_003.png"


# ---------------------------------------------------------------------------
# 6. Power-of-Two (POT) Texture Optimization Tests
# ---------------------------------------------------------------------------

class TestPowerOfTwoOptimization:
    """Tests for power-of-two texture padding for GPU compatibility."""

    def test_power_of_two_grid_packing(self):
        # 6 frames of 30x40 in 3x2 grid -> content is 90x80
        # Next power of two: width -> 128, height -> 128
        frames = create_frame_sequence(6, size=(30, 40))
        packer = AtlasPacker()

        atlas = packer.pack(
            frames,
            layout=AtlasLayout.GRID_MATRIX,
            power_of_two=True,
        )

        assert atlas.width == 128
        assert atlas.height == 128
        assert atlas.size == (128, 128)

        # Content in top-left (90x80) should match; outside should be 0
        arr = atlas.to_numpy()
        assert np.all(arr[:, 90:] == 0)  # Right padding area is transparent
        assert np.all(arr[80:, :] == 0)  # Bottom padding area is transparent

    def test_power_of_two_already_pot(self):
        # Frames 64x64, 4 frames in 2x2 grid -> 128x128 already POT
        frames = create_frame_sequence(4, size=(64, 64))
        packer = AtlasPacker()

        atlas = packer.pack(
            frames,
            layout=AtlasLayout.GRID_MATRIX,
            power_of_two=True,
        )

        assert atlas.width == 128
        assert atlas.height == 128

    def test_square_power_of_two(self):
        # Horizontal strip of 4 frames of 50x50 -> 200x50
        # Normal POT: 256x64. Square POT: 256x256
        frames = create_frame_sequence(4, size=(50, 50))
        packer = AtlasPacker()

        atlas = packer.pack(
            frames,
            layout=AtlasLayout.HORIZONTAL_STRIP,
            power_of_two=True,
            square_pot=True,
        )

        assert atlas.width == 256
        assert atlas.height == 256


# ---------------------------------------------------------------------------
# 7. Padding / Spacing Tests
# ---------------------------------------------------------------------------

class TestAtlasPadding:
    """Tests for inter-frame padding."""

    def test_horizontal_strip_padding(self):
        w, h, pad = 32, 48, 4
        frames = create_frame_sequence(4, size=(w, h))
        packer = AtlasPacker()

        atlas = packer.pack(
            frames, layout=AtlasLayout.HORIZONTAL_STRIP, padding=pad
        )

        # Expected width: 4 * 32 + 3 * 4 = 128 + 12 = 140
        expected_w = 4 * w + 3 * pad
        assert atlas.width == expected_w
        assert atlas.height == h

        # Check bboxes
        for i, f in enumerate(atlas.frames):
            assert f.bbox == (i * (w + pad), 0, w, h)

    def test_grid_matrix_padding(self):
        w, h, pad = 32, 48, 6
        frames = create_frame_sequence(4, size=(w, h))  # 2x2 grid
        packer = AtlasPacker()

        atlas = packer.pack(
            frames, layout=AtlasLayout.GRID_MATRIX, padding=pad
        )

        # 2 cols -> 2*32 + 1*6 = 70; 2 rows -> 2*48 + 1*6 = 102
        assert atlas.width == 2 * w + 1 * pad
        assert atlas.height == 2 * h + 1 * pad


# ---------------------------------------------------------------------------
# 8. Frame Resizing & Sizing Standardization
# ---------------------------------------------------------------------------

class TestFrameSizeStandardization:
    """Tests for explicit frame_size targeting."""

    def test_explicit_frame_size_resizes_or_pads(self):
        frames = create_frame_sequence(4, size=(32, 32))
        packer = AtlasPacker()

        atlas = packer.pack(
            frames,
            layout=AtlasLayout.HORIZONTAL_STRIP,
            frame_size=(64, 64),
        )

        assert atlas.width == 4 * 64
        assert atlas.height == 64
        for f in atlas.frames:
            assert f.size == (64, 64)

    def test_mixed_input_types_pil_and_numpy(self):
        """AtlasPacker should accept raw numpy arrays, PIL Images, or Frames."""
        np_frame = np.full((32, 32, 4), 128, dtype=np.uint8)
        pil_frame = Image.new("RGBA", (32, 32), (255, 0, 0, 255))
        frame_obj = create_solid_frame(2, size=(32, 32))

        packer = AtlasPacker()
        atlas = packer.pack([np_frame, pil_frame, frame_obj], layout=AtlasLayout.HORIZONTAL_STRIP)

        assert atlas.total_frames == 3
        assert atlas.width == 96
        assert atlas.height == 32

    def test_heterogeneous_frame_sizes_auto_standardized(self):
        """Frames of varying sizes should be bottom-aligned and padded to max dimensions."""
        f0 = create_solid_frame(0, size=(20, 30))
        f1 = create_solid_frame(1, size=(40, 50))
        packer = AtlasPacker()

        atlas = packer.pack([f0, f1], layout=AtlasLayout.HORIZONTAL_STRIP)

        # Max width 40, max height 50 -> 2 frames in strip: 80 x 50
        assert atlas.width == 80
        assert atlas.height == 50
        assert atlas.frames[0].size == (40, 50)
        assert atlas.frames[1].size == (40, 50)


# ---------------------------------------------------------------------------
# 9. Saving Atlas to Disk
# ---------------------------------------------------------------------------

class TestAtlasDiskExport:
    """Tests for saving sprite sheet PNG to disk."""

    def test_save_atlas_creates_lossless_rgba_png(self, tmp_path):
        frames = create_frame_sequence(6, size=(32, 48))
        packer = AtlasPacker()
        atlas = packer.pack(frames, layout=AtlasLayout.HORIZONTAL_STRIP)

        out_path = tmp_path / "fox_run_strip.png"
        saved_path = packer.save(atlas, output_path=out_path)

        assert saved_path.exists()
        assert saved_path == out_path

        # Verify saved image properties
        saved_img = Image.open(saved_path)
        assert saved_img.mode == "RGBA"
        assert saved_img.size == (6 * 32, 48)

    def test_save_atlas_creates_parent_directories(self, tmp_path):
        frames = create_frame_sequence(4, size=(20, 20))
        packer = AtlasPacker()
        atlas = packer.pack(frames, layout=AtlasLayout.GRID_MATRIX)

        deep_path = tmp_path / "nested" / "sub" / "folder" / "atlas.png"
        saved_path = packer.save(atlas, output_path=deep_path)

        assert saved_path.exists()


# ---------------------------------------------------------------------------
# 10. Animated Preview Generator (GIF & WebP)
# ---------------------------------------------------------------------------

class TestAnimatedPreviewGenerator:
    """Tests for animated preview generation (GIF & WebP) with transparency."""

    def test_export_animated_gif(self, tmp_path):
        frames = create_frame_sequence(8, size=(32, 32))
        generator = AnimatedPreviewGenerator()

        gif_path = tmp_path / "preview.gif"
        out = generator.create_gif(frames, output_path=gif_path, fps=12)

        assert out.exists()
        assert out == gif_path

        # Inspect GIF
        gif_img = Image.open(out)
        assert gif_img.format == "GIF"
        assert gif_img.is_animated
        assert gif_img.n_frames == 8

    def test_export_animated_webp(self, tmp_path):
        frames = create_frame_sequence(8, size=(32, 32))
        generator = AnimatedPreviewGenerator()

        webp_path = tmp_path / "preview.webp"
        out = generator.create_webp(frames, output_path=webp_path, fps=12)

        assert out.exists()
        assert out == webp_path

        # Inspect WebP
        webp_img = Image.open(out)
        assert webp_img.format == "WEBP"
        assert webp_img.is_animated
        assert webp_img.n_frames == 8

    def test_preview_with_transparent_background(self, tmp_path):
        """Preview GIF & WebP should preserve transparency without black halos."""
        # Create 2 frames with transparent perimeter and moving character
        arr0 = np.zeros((32, 32, 4), dtype=np.uint8)
        arr0[8:20, 8:20] = (255, 128, 0, 255)  # Orange square at (8, 8)
        f0 = Frame(index=0, image=arr0)

        arr1 = np.zeros((32, 32, 4), dtype=np.uint8)
        arr1[12:24, 8:20] = (255, 128, 0, 255)  # Orange square moved down
        f1 = Frame(index=1, image=arr1)

        generator = AnimatedPreviewGenerator()
        gif_path = tmp_path / "transp.gif"
        generator.create_gif([f0, f1], output_path=gif_path)

        assert gif_path.exists()
        img = Image.open(gif_path)
        assert img.is_animated
        assert img.n_frames == 2
        # Check that perimeter pixel (0, 0) is transparent
        assert img.info.get("transparency") is not None
        p_val = img.getpixel((0, 0))
        assert p_val == img.info["transparency"]

    def test_animated_preview_from_packer_helper(self, tmp_path):
        """AtlasPacker should provide convenient helper to export previews."""
        frames = create_frame_sequence(4, size=(24, 24))
        packer = AtlasPacker()

        gif_path = tmp_path / "direct.gif"
        packer.create_preview_gif(frames, output_path=gif_path, fps=10)
        assert gif_path.exists()

        webp_path = tmp_path / "direct.webp"
        packer.create_preview_webp(frames, output_path=webp_path, fps=10)
        assert webp_path.exists()


# ---------------------------------------------------------------------------
# 11. Error Handling & Validation
# ---------------------------------------------------------------------------

class TestAtlasPackerErrors:
    """Tests for edge cases and exception handling."""

    def test_empty_frame_sequence_raises_atlas_pack_error(self):
        packer = AtlasPacker()
        with pytest.raises(AtlasPackError, match="empty"):
            packer.pack([], layout=AtlasLayout.HORIZONTAL_STRIP)

    def test_negative_padding_raises_atlas_pack_error(self):
        frames = create_frame_sequence(4)
        packer = AtlasPacker()
        with pytest.raises(AtlasPackError, match="padding"):
            packer.pack(frames, layout=AtlasLayout.HORIZONTAL_STRIP, padding=-1)

    def test_invalid_layout_string_raises_atlas_pack_error(self):
        frames = create_frame_sequence(4)
        packer = AtlasPacker()
        with pytest.raises(AtlasPackError, match="layout"):
            packer.pack(frames, layout="invalid_circular_layout")

    def test_invalid_fps_for_preview_raises_atlas_pack_error(self, tmp_path):
        frames = create_frame_sequence(4)
        generator = AnimatedPreviewGenerator()
        with pytest.raises(AtlasPackError, match="fps"):
            generator.create_gif(frames, output_path=tmp_path / "bad.gif", fps=0)
        with pytest.raises(AtlasPackError, match="fps"):
            generator.create_gif(frames, output_path=tmp_path / "bad.gif", fps=-5)

    def test_empty_frames_for_preview_raises_atlas_pack_error(self, tmp_path):
        generator = AnimatedPreviewGenerator()
        with pytest.raises(AtlasPackError, match="empty"):
            generator.create_gif([], output_path=tmp_path / "empty.gif")


# ---------------------------------------------------------------------------
# 12. Real Character Benchmark Asset (fox_after.png)
# ---------------------------------------------------------------------------

class TestRealAssetPacking:
    """Tests packing with the benchmark asset examples/fox_after.png."""

    @pytest.fixture
    def fox_frames(self):
        fox_path = Path("examples/fox_after.png")
        if not fox_path.exists():
            pytest.skip("examples/fox_after.png not found")
        fox_img = Image.open(fox_path).convert("RGBA")
        # Sub-sample/resize for fast unit test
        small_fox = fox_img.resize((64, 96), Image.Resampling.LANCZOS)
        # Create 8 frames with simulated phase shifts
        frames = []
        for i in range(8):
            arr = np.array(small_fox).copy()
            # Slight color tint or marker to differentiate frames
            arr[:, :, 0] = np.clip(arr[:, :, 0].astype(int) + i * 5, 0, 255).astype(np.uint8)
            frames.append(Frame(index=i, image=arr, duration_ms=83.33))
        return frames

    def test_fox_atlas_grid_and_strip(self, fox_frames, tmp_path):
        packer = AtlasPacker()

        # Test horizontal strip
        strip_atlas = packer.pack(fox_frames, layout=AtlasLayout.HORIZONTAL_STRIP)
        assert strip_atlas.width == 8 * 64
        assert strip_atlas.height == 96
        strip_path = tmp_path / "fox_strip.png"
        packer.save(strip_atlas, strip_path)
        assert strip_path.exists()

        # Test grid matrix (4x2)
        grid_atlas = packer.pack(fox_frames, layout=AtlasLayout.GRID_MATRIX, columns=4)
        assert grid_atlas.width == 4 * 64
        assert grid_atlas.height == 2 * 96
        grid_path = tmp_path / "fox_grid.png"
        packer.save(grid_atlas, grid_path)
        assert grid_path.exists()

    def test_fox_animated_previews(self, fox_frames, tmp_path):
        packer = AtlasPacker()
        gif_path = tmp_path / "fox_preview.gif"
        webp_path = tmp_path / "fox_preview.webp"

        packer.create_preview_gif(fox_frames, gif_path, fps=12)
        packer.create_preview_webp(fox_frames, webp_path, fps=12)

        assert gif_path.exists()
        assert webp_path.exists()
        assert Image.open(gif_path).is_animated
        assert Image.open(webp_path).is_animated


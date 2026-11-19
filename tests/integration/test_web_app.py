"""Integration tests for Phase 10: Interactive Web Studio (Feature 6.5).

Validates:
- Gradio App construction (gr.Blocks) and UI component layout.
- Animation generation endpoint with synthetic character and benchmark fox.
- Frame scrubber interaction and single-frame extraction.
- Interactive onion-skin toggle and composite preview.
- Individual frames ZIP bundle packaging and download.
- CLI entry point `pyactionsprite-web` help screen.
"""

import json
from pathlib import Path
import zipfile
import gradio as gr
import numpy as np
import pytest
from PIL import Image

from py_action_sprite.domain.enums import ActionType, AtlasLayout, ManifestFormat
from py_action_sprite.web.app import (
    WebStudioService,
    build_web_studio,
    create_frames_zip,
)


@pytest.fixture
def synthetic_character_rgba() -> Image.Image:
    """Create a synthetic 128x128 character RGBA image."""
    img = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    # Head
    for y in range(20, 50):
        for x in range(48, 80):
            img.putpixel((x, y), (255, 100, 50, 255))
    # Torso
    for y in range(50, 90):
        for x in range(40, 88):
            img.putpixel((x, y), (50, 150, 255, 255))
    # Left leg
    for y in range(90, 118):
        for x in range(44, 56):
            img.putpixel((x, y), (30, 30, 30, 255))
    # Right leg
    for y in range(90, 118):
        for x in range(72, 84):
            img.putpixel((x, y), (30, 30, 30, 255))
    return img


@pytest.fixture
def studio_service(tmp_path: Path) -> WebStudioService:
    """Instantiate a WebStudioService pointing to a temporary working directory."""
    return WebStudioService(working_dir=tmp_path / "web_output")


# ============================================================================
# 1. Gradio Blocks App Construction Tests
# ============================================================================

class TestWebStudioAppConstruction:
    """Verify that build_web_studio constructs a complete Gradio application."""

    def test_build_web_studio_returns_blocks(self):
        demo = build_web_studio()
        assert isinstance(demo, gr.Blocks)
        assert "PyActionSprite" in demo.title or "Studio" in demo.title

    def test_app_contains_required_components(self):
        demo = build_web_studio()
        # Ensure blocks tree has components
        component_types = [type(c).__name__ for c in demo.blocks.values()]
        assert "Image" in component_types
        assert "Dropdown" in component_types
        assert "Slider" in component_types
        assert "Button" in component_types
        assert "Checkbox" in component_types
        assert "File" in component_types


# ============================================================================
# 2. Studio Service & Generation Pipeline Tests
# ============================================================================

class TestWebStudioServiceGeneration:
    """Verify end-to-end generation through WebStudioService."""

    def test_generate_animation_synthetic(
        self, studio_service: WebStudioService, synthetic_character_rgba: Image.Image
    ):
        result = studio_service.generate_animation(
            image=synthetic_character_rgba,
            action="run",
            number_of_frames=6,
            fps=12,
            layout="horizontal_strip",
            manifest_format="generic",
            squash_stretch=True,
            ground_alignment=True,
            refine_edges=False,  # faster for unit tests
        )

        # Result checks
        assert result.atlas_image is not None
        assert isinstance(result.atlas_image, Image.Image)
        assert result.total_frames == 6

        # GIF Preview
        assert result.gif_path is not None
        assert Path(result.gif_path).exists()
        assert Path(result.gif_path).suffix.lower() == ".gif"

        # Manifest JSON
        assert result.manifest_path is not None
        assert Path(result.manifest_path).exists()
        with open(result.manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            assert "meta" in data
            assert "frames" in data
            assert len(data["frames"]) == 6

        # Frames ZIP
        assert result.zip_path is not None
        assert Path(result.zip_path).exists()
        with zipfile.ZipFile(result.zip_path, "r") as zf:
            namelist = zf.namelist()
            assert len(namelist) == 6
            assert "frame_000.png" in namelist

        # Initial frame preview & onion skin
        assert result.current_frame_image is not None
        assert result.onion_skin_image is not None
        assert "Generated 6 frames" in result.status_message

    def test_generate_animation_fox_benchmark(
        self, studio_service: WebStudioService
    ):
        fox_path = Path("examples/fox_after.png")
        if not fox_path.exists():
            pytest.skip("examples/fox_after.png not found")

        with Image.open(fox_path) as fox_img:
            result = studio_service.generate_animation(
                image=fox_img,
                action="jump",
                number_of_frames=4,
                fps=10,
                layout="grid",
                manifest_format="godot",
                squash_stretch=True,
                ground_alignment=True,
                refine_edges=False,
            )

        assert result.atlas_image is not None
        assert result.total_frames == 4
        assert Path(result.gif_path).exists()
        assert Path(result.manifest_path).exists()


# ============================================================================
# 3. Interactive Frame Scrubber & Onion-Skinning Tests
# ============================================================================

class TestWebStudioScrubberAndOnionSkin:
    """Verify frame scrubbing and dynamic onion skin overlay in the Web UI."""

    def test_scrub_frame_selection(
        self, studio_service: WebStudioService, synthetic_character_rgba: Image.Image
    ):
        gen_result = studio_service.generate_animation(
            image=synthetic_character_rgba,
            action="walk",
            number_of_frames=6,
            fps=12,
            refine_edges=False,
        )

        # Scrub to frame index 3
        scrub_result = studio_service.scrub_frame(frame_index=3, show_onion_skin=False)
        assert scrub_result.preview_image is not None
        assert isinstance(scrub_result.preview_image, Image.Image)
        assert scrub_result.frame_index == 3

    def test_scrub_frame_with_onion_skin_enabled(
        self, studio_service: WebStudioService, synthetic_character_rgba: Image.Image
    ):
        gen_result = studio_service.generate_animation(
            image=synthetic_character_rgba,
            action="run",
            number_of_frames=6,
            fps=12,
            refine_edges=False,
        )

        # Scrub to frame index 2 with onion skin enabled
        scrub_result = studio_service.scrub_frame(frame_index=2, show_onion_skin=True)
        assert scrub_result.preview_image is not None
        assert scrub_result.onion_skin_image is not None
        assert isinstance(scrub_result.onion_skin_image, Image.Image)

    def test_toggle_onion_skin(
        self, studio_service: WebStudioService, synthetic_character_rgba: Image.Image
    ):
        gen_result = studio_service.generate_animation(
            image=synthetic_character_rgba,
            action="idle",
            number_of_frames=4,
            fps=8,
            refine_edges=False,
        )

        # Toggle onion skin ON
        img_on = studio_service.get_display_image(frame_index=1, show_onion_skin=True)
        assert img_on is not None

        # Toggle onion skin OFF
        img_off = studio_service.get_display_image(frame_index=1, show_onion_skin=False)
        assert img_off is not None


# ============================================================================
# 4. ZIP Frame Packaging Tests
# ============================================================================

class TestWebStudioZipPackaging:
    """Verify creation of downloadable zip archives containing individual frames."""

    def test_create_frames_zip(self, tmp_path: Path):
        frames = [
            Image.new("RGBA", (64, 64), (255, 0, 0, 255)),
            Image.new("RGBA", (64, 64), (0, 255, 0, 255)),
            Image.new("RGBA", (64, 64), (0, 0, 255, 255)),
        ]
        zip_path = tmp_path / "test_frames.zip"
        created_path = create_frames_zip(frames, output_path=zip_path)

        assert created_path.exists()
        with zipfile.ZipFile(created_path, "r") as zf:
            names = zf.namelist()
            assert len(names) == 3
            assert "frame_000.png" in names
            assert "frame_001.png" in names
            assert "frame_002.png" in names


# ============================================================================
# 5. CLI Entry Point Tests
# ============================================================================

class TestWebStudioCLI:
    """Verify pyactionsprite-web CLI command help and structure."""

    def test_cli_help(self):
        from click.testing import CliRunner
        from py_action_sprite.web.app import cli_main

        runner = CliRunner()
        result = runner.invoke(cli_main, ["--help"])
        assert result.exit_code == 0
        assert "pyactionsprite-web" in result.output or "Interactive Web Studio" in result.output
        assert "--port" in result.output
        assert "--host" in result.output
        assert "--share" in result.output
        assert "--with-comfyui" in result.output

    def test_cli_launches_comfyui(self):
        from unittest.mock import MagicMock, patch
        from click.testing import CliRunner
        from py_action_sprite.web.app import cli_main

        runner = CliRunner()
        with patch("py_action_sprite.web.app.ComfyUIManager") as mock_mgr_cls:
            mock_mgr = MagicMock()
            mock_mgr_cls.return_value = mock_mgr
            with patch("py_action_sprite.web.app.build_web_studio") as mock_build:
                mock_demo = MagicMock()
                mock_build.return_value = mock_demo

                result = runner.invoke(cli_main, ["--with-comfyui", "--no-inbrowser"])
                assert result.exit_code == 0
                mock_mgr.start_server.assert_called_once_with(lowvram=True, wait_ready=True)

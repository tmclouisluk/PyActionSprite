"""Integration tests for ActionSpritePipeline with pluggable engines (Phase 5)."""

import pytest
import numpy as np
import cv2
from pathlib import Path

from py_action_sprite.domain.enums import EngineType
from py_action_sprite.domain.models import PipelineResult
from py_action_sprite.services.pipeline import ActionSpritePipeline


@pytest.fixture
def test_character():
    """Create a 150x200 character image."""
    h, w = 200, 150
    img = np.zeros((h, w, 4), dtype=np.uint8)
    cv2.circle(img, (75, 40), 20, (255, 200, 150, 255), -1)  # Head
    cv2.rectangle(img, (55, 60), (95, 130), (50, 100, 200, 255), -1)  # Torso
    cv2.rectangle(img, (35, 70), (55, 120), (200, 50, 50, 255), -1)  # L Arm
    cv2.rectangle(img, (95, 70), (115, 120), (200, 50, 50, 255), -1)  # R Arm
    cv2.rectangle(img, (55, 130), (75, 190), (50, 150, 50, 255), -1)  # L Leg
    cv2.rectangle(img, (75, 130), (95, 190), (50, 150, 50, 255), -1)  # R Leg
    return img


class TestPipelineEnginesIntegration:
    """Integration test suite for pipeline execution with different engines."""

    def test_pipeline_generate_with_animated_drawings_engine(self, test_character, tmp_path):
        """Verify pipeline execution using the animated_drawings engine."""
        pipeline = ActionSpritePipeline()
        output_png = tmp_path / "animated_fox_run.png"

        result = pipeline.generate(
            input_image=test_character,
            action="run",
            number_of_frames=4,
            output_path=output_png,
            engine="animated_drawings",
            export_gif=True,
            export_json=True,
        )

        assert isinstance(result, PipelineResult)
        assert len(result.frames) == 4
        assert result.atlas_path.exists()
        assert result.gif_path is not None and result.gif_path.exists()
        assert result.manifest_path is not None and result.manifest_path.exists()

    def test_pipeline_generate_with_procedural_engine(self, test_character, tmp_path):
        """Verify backwards compatibility using procedural engine."""
        pipeline = ActionSpritePipeline()
        output_png = tmp_path / "procedural_run.png"

        result = pipeline.generate(
            input_image=test_character,
            action="run",
            number_of_frames=4,
            output_path=output_png,
            engine="procedural",
        )

        assert isinstance(result, PipelineResult)
        assert len(result.frames) == 4
        assert result.atlas_path.exists()

    def test_pipeline_generate_fox_animated_drawings(self, tmp_path):
        """Verify generating a full run cycle for examples/fox_after.png with animated_drawings."""
        fox_path = Path("examples/fox_after.png")
        if not fox_path.exists():
            pytest.skip("examples/fox_after.png not found")

        pipeline = ActionSpritePipeline()
        output_png = tmp_path / "fox_atlas.png"

        result = pipeline.generate(
            input_image=fox_path,
            action="run",
            number_of_frames=6,
            output_path=output_png,
            engine="animated_drawings",
        )

        assert len(result.frames) == 6
        assert result.atlas_path.exists()

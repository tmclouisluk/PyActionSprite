"""Integration tests for ComfyUI engine in ActionSpritePipeline and CLI (Phase 4)."""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
from PIL import Image
import pytest
from click.testing import CliRunner

from py_action_sprite.cli.main import cli
from py_action_sprite.core.engines.comfyui.client import ComfyUIClient
from py_action_sprite.core.engines.comfyui.engine import ComfyUIEngine
from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.models import PipelineConfig, PipelineResult
from py_action_sprite.services.pipeline import ActionSpritePipeline


@pytest.fixture
def test_character_png(tmp_path):
    """Generate a temporary clean RGBA character PNG."""
    img_path = tmp_path / "hero.png"
    arr = np.zeros((128, 128, 4), dtype=np.uint8)
    arr[30:100, 40:90] = [220, 100, 50, 255]
    Image.fromarray(arr, mode="RGBA").save(img_path)
    return img_path


def _create_mock_comfyui_engine():
    """Helper to construct a ComfyUIEngine with mocked client."""
    mock_client = MagicMock(spec=ComfyUIClient)
    mock_client.upload_image.side_effect = ["hero_ref.png", "pose_strip.png"]

    # 4-frame strip of 128x128
    strip = np.full((128, 512, 3), (0, 255, 0), dtype=np.uint8)
    for k in range(4):
        strip[30:100, k * 128 + 40 : k * 128 + 90] = [220, 100, 50]

    buf = io.BytesIO()
    Image.fromarray(strip, mode="RGB").save(buf, format="PNG")
    mock_client.generate_and_fetch.return_value = buf.getvalue()

    from py_action_sprite.core.postprocess import PyReBackBridge
    engine = ComfyUIEngine(client=mock_client, pyreback_bridge=PyReBackBridge(use_mock=True))
    return engine


def test_pipeline_generate_with_comfyui_engine(test_character_png, tmp_path):
    """Verify ActionSpritePipeline executes end-to-end with engine='comfyui'."""
    engine = _create_mock_comfyui_engine()
    out_dir = tmp_path / "output_comfy"

    pipeline = ActionSpritePipeline(engine=engine)
    result = pipeline.generate(
        input_image=test_character_png,
        action=ActionType.RUN,
        number_of_frames=4,
        output_path=out_dir,
        engine=engine,
        clean_input=False,
        export_frames=True,
    )

    assert isinstance(result, PipelineResult)
    assert result.atlas_path is not None
    assert result.atlas_path.exists()
    assert result.manifest_path is not None
    assert result.manifest_path.exists()
    assert result.gif_path is not None
    assert result.gif_path.exists()
    assert len(result.frames) == 4


def test_cli_comfyui_options(test_character_png, tmp_path):
    """Verify CLI accepts --engine comfyui and comfyui specific options."""
    runner = CliRunner()
    out_dir = tmp_path / "cli_out"

    with patch("py_action_sprite.services.pipeline.ActionSpritePipeline.generate") as mock_generate:
        mock_generate.return_value = PipelineResult(
            atlas_path=out_dir / "atlas.png",
            manifest_path=out_dir / "manifest.json",
            gif_path=out_dir / "preview.gif",
            frames=[],
        )

        result = runner.invoke(
            cli,
            [
                "--input", str(test_character_png),
                "--action", "run",
                "--frames", "4",
                "--engine", "comfyui",
                "--output", str(out_dir),
                "--comfyui-server", "127.0.0.1:8188",
            ],
        )

        assert result.exit_code == 0
        assert mock_generate.called
        call_kwargs = mock_generate.call_args[1]
        assert call_kwargs["engine"] == "comfyui"


def test_web_studio_service_comfyui(test_character_png, tmp_path):
    """Verify WebStudioService correctly handles engine='comfyui'."""
    from py_action_sprite.web.app import WebStudioService

    engine = _create_mock_comfyui_engine()
    pipeline = ActionSpritePipeline(engine=engine)
    studio = WebStudioService(pipeline=pipeline, working_dir=tmp_path / "web_session")

    with Image.open(test_character_png) as hero_img:
        res = studio.generate_animation(
            image=hero_img,
            action="run",
            number_of_frames=4,
            fps=12,
            engine="comfyui",
            comfyui_server="127.0.0.1:8188",
        )

    assert res.total_frames == 4
    assert res.atlas_image is not None
    assert res.gif_path is not None
    assert res.manifest_path is not None
    assert "Generated 4 frames" in res.status_message


"""Integration tests and end-to-end benchmarks for Phase 8: Pipeline Orchestrator & Benchmark.

Validates the complete end-to-end ActionSpritePipeline against the real-world benchmark
asset `examples/fox_after.png` (400x600 RGBA), testing:
- Benchmark 1: 8-frame Run Cycle with horizontal strip layout, manifest, and animated GIF.
- Benchmark 2: 6-frame Jump Action with grid matrix layout, squash & stretch, and manifest.
- Multi-engine manifest exports (Godot 4, Unity, Phaser Array/Hash, Generic).
- Layout variants (Vertical strip, Individual frames).
- Custom frame sizing, ground anchoring, and edge refinement.
- In-memory image inputs (PIL Image, numpy array).
- Validation error handling for non-existent files and invalid parameters.
"""

import json
from pathlib import Path
from typing import Generator
import numpy as np
import pytest
from PIL import Image

from py_action_sprite import (
    ActionSpritePipeline,
    ActionType,
    AnchorMode,
    AtlasLayout,
    ConfigurationError,
    Frame,
    KinematicError,
    ManifestFormat,
    ManifestGenerator,
    PipelineConfig,
    PipelineResult,
    SpriteAtlas,
)
from py_action_sprite.core.postprocess import PyReBackBridge


BENCHMARK_FOX_PATH = Path("examples/fox_after.png").resolve()


@pytest.fixture(scope="session")
def fox_image_path() -> Path:
    """Ensure benchmark asset exists and return its path."""
    assert BENCHMARK_FOX_PATH.exists(), f"Benchmark asset missing at {BENCHMARK_FOX_PATH}"
    return BENCHMARK_FOX_PATH


@pytest.fixture
def test_output_dir(tmp_path: Path) -> Path:
    """Temporary directory for output files during integration tests."""
    out = tmp_path / "pipeline_output"
    out.mkdir(parents=True, exist_ok=True)
    return out


@pytest.fixture
def mock_pyreback_bridge() -> PyReBackBridge:
    """Fast deterministic PyReBackBridge instance using mock segmenter."""
    return PyReBackBridge(use_mock=True)


# ============================================================================
# 1. Benchmark Test 1: 8-Frame Run Cycle (Horizontal Strip)
# ============================================================================

class TestFoxRunCycleBenchmark:
    """Benchmark Test 1: 8-frame Run cycle with horizontal_strip layout on fox_after.png."""

    def test_benchmark_fox_run_8_frames_horizontal_strip(
        self, fox_image_path: Path, test_output_dir: Path
    ):
        """Test full pipeline on fox_after.png for 8-frame run action with horizontal strip."""
        out_png = test_output_dir / "fox_run_strip.png"

        pipeline = ActionSpritePipeline()
        result = pipeline.generate(
            input_image=fox_image_path,
            action=ActionType.RUN,
            number_of_frames=8,
            layout=AtlasLayout.HORIZONTAL_STRIP,
            output_path=out_png,
            fps=12,
            export_gif=True,
            export_json=True,
            ground_alignment=True,
            squash_stretch=True,
        )

        # 1. Verify PipelineResult structure
        assert isinstance(result, PipelineResult)
        assert result.atlas_path == out_png
        assert result.atlas_path.exists()
        assert result.manifest_path is not None
        assert result.manifest_path.exists()
        assert result.gif_path is not None
        assert result.gif_path.exists()
        assert len(result.frames) == 8
        assert isinstance(result.atlas, SpriteAtlas)

        # 2. Verify Output Atlas PNG (Lossless 32-bit RGBA)
        with Image.open(result.atlas_path) as atlas_img:
            assert atlas_img.format == "PNG"
            assert atlas_img.mode == "RGBA"
            # 8 frames side by side: width should be 8 * frame_width
            w, h = atlas_img.size
            assert w == 8 * 400
            assert h == 600

            # Verify non-trivial alpha (contains visible character data)
            alpha_channel = np.array(atlas_img.split()[-1])
            assert np.any(alpha_channel > 0)
            assert not np.all(alpha_channel == 0)

        # 3. Verify Manifest JSON
        with open(result.manifest_path, "r", encoding="utf-8") as f:
            manifest_data = json.load(f)

        assert manifest_data["meta"]["app"] == "PyActionSprite"
        assert manifest_data["meta"]["action"] == "run"
        assert manifest_data["meta"]["total_frames"] == 8
        assert manifest_data["meta"]["fps"] == 12
        assert len(manifest_data["frames"]) == 8

        # Validate against generic JSON schema
        validator = ManifestGenerator()
        assert validator.validate(manifest_data, format=ManifestFormat.GENERIC_JSON) is True

        # 4. Verify Animated Preview GIF
        with Image.open(result.gif_path) as gif_img:
            assert gif_img.format == "GIF"
            assert getattr(gif_img, "is_animated", False) is True
            assert gif_img.n_frames == 8


# ============================================================================
# 2. Benchmark Test 2: 6-Frame Jump Action (Grid Matrix & Squash/Stretch)
# ============================================================================

class TestFoxJumpActionBenchmark:
    """Benchmark Test 2: 6-frame Jump action with grid matrix layout & squash/stretch."""

    def test_benchmark_fox_jump_6_frames_grid_matrix(
        self, fox_image_path: Path, test_output_dir: Path
    ):
        """Test full pipeline on fox_after.png for 6-frame jump action in 3x2 grid layout."""
        out_png = test_output_dir / "fox_jump_grid.png"

        pipeline = ActionSpritePipeline()
        result = pipeline.generate(
            input_image=fox_image_path,
            action=ActionType.JUMP,
            number_of_frames=6,
            layout=AtlasLayout.GRID_MATRIX,
            output_path=out_png,
            fps=10,
            export_gif=True,
            export_json=True,
            ground_alignment=True,
            squash_stretch=True,
        )

        # 1. Verify PipelineResult
        assert isinstance(result, PipelineResult)
        assert result.atlas_path == out_png
        assert result.atlas_path.exists()
        assert result.manifest_path is not None
        assert result.manifest_path.exists()
        assert result.gif_path is not None
        assert result.gif_path.exists()
        assert len(result.frames) == 6

        # 2. Verify Output Atlas PNG (Grid 3 cols x 2 rows)
        with Image.open(result.atlas_path) as atlas_img:
            assert atlas_img.format == "PNG"
            assert atlas_img.mode == "RGBA"
            w, h = atlas_img.size
            # 3 columns of 400px = 1200, 2 rows of 600px = 1200
            assert w == 3 * 400
            assert h == 2 * 600

        # 3. Verify Manifest JSON
        with open(result.manifest_path, "r", encoding="utf-8") as f:
            manifest_data = json.load(f)

        assert manifest_data["meta"]["action"] == "jump"
        assert manifest_data["meta"]["total_frames"] == 6
        assert len(manifest_data["frames"]) == 6

        # 4. Verify Animated Preview GIF
        with Image.open(result.gif_path) as gif_img:
            assert gif_img.format == "GIF"
            assert gif_img.n_frames == 6


# ============================================================================
# 3. Multi-Engine Manifest Exports (Feature 6.4)
# ============================================================================

class TestPipelineManifestFormats:
    """Tests pipeline integration with Godot 4, Unity, Phaser, and Generic manifest adapters."""

    @pytest.mark.parametrize(
        "manifest_fmt",
        [
            ManifestFormat.GODOT_4,
            ManifestFormat.UNITY_ATLAS,
            ManifestFormat.PHASER_ARRAY,
            ManifestFormat.PHASER_HASH,
            ManifestFormat.GENERIC_JSON,
        ],
    )
    def test_pipeline_engine_manifests(
        self,
        fox_image_path: Path,
        test_output_dir: Path,
        manifest_fmt: ManifestFormat,
    ):
        out_png = test_output_dir / f"fox_{manifest_fmt.value}.png"
        pipeline = ActionSpritePipeline()
        result = pipeline.generate(
            input_image=fox_image_path,
            action=ActionType.WALK,
            number_of_frames=4,
            manifest_format=manifest_fmt,
            output_path=out_png,
            export_gif=False,
            export_json=True,
        )

        assert result.manifest_path is not None
        assert result.manifest_path.exists()

        with open(result.manifest_path, "r", encoding="utf-8") as f:
            manifest_dict = json.load(f)

        validator = ManifestGenerator()
        assert validator.validate(manifest_dict, format=manifest_fmt) is True


# ============================================================================
# 4. Layout Configurations & Frame Dumper (Feature 6.3)
# ============================================================================

class TestPipelineLayoutsAndExports:
    """Tests vertical strip layout, individual frames export, and power-of-two padding."""

    def test_vertical_strip_layout(self, fox_image_path: Path, test_output_dir: Path):
        out_png = test_output_dir / "fox_vertical.png"
        pipeline = ActionSpritePipeline()
        result = pipeline.generate(
            input_image=fox_image_path,
            action=ActionType.IDLE,
            number_of_frames=4,
            layout=AtlasLayout.VERTICAL_STRIP,
            output_path=out_png,
        )

        with Image.open(result.atlas_path) as img:
            assert img.size == (400, 4 * 600)

    def test_export_individual_frames_alongside_atlas(
        self, fox_image_path: Path, test_output_dir: Path
    ):
        out_png = test_output_dir / "fox_with_frames.png"
        pipeline = ActionSpritePipeline()
        result = pipeline.generate(
            input_image=fox_image_path,
            action=ActionType.RUN,
            number_of_frames=4,
            output_path=out_png,
            export_frames=True,
        )

        assert len(result.frame_paths) == 4
        for i, frame_p in enumerate(result.frame_paths):
            assert frame_p.exists()
            assert frame_p.name == f"frame_{i:03d}.png"
            with Image.open(frame_p) as f_img:
                assert f_img.mode == "RGBA"

    def test_individual_frames_layout_mode(
        self, fox_image_path: Path, test_output_dir: Path
    ):
        out_dir = test_output_dir / "only_frames"
        pipeline = ActionSpritePipeline()
        result = pipeline.generate(
            input_image=fox_image_path,
            action=ActionType.ATTACK,
            number_of_frames=4,
            layout=AtlasLayout.INDIVIDUAL_FRAMES,
            output_path=out_dir,
            export_gif=False,
        )

        assert len(result.frame_paths) == 4
        for f_path in result.frame_paths:
            assert f_path.exists()


# ============================================================================
# 5. Configuration Object & Fine-Grained Options
# ============================================================================

class TestPipelineConfigurationAndCustomization:
    """Tests using PipelineConfig objects, custom frame size, and edge refinement."""

    def test_pipeline_with_pipeline_config_object(
        self, fox_image_path: Path, test_output_dir: Path
    ):
        out_png = test_output_dir / "fox_from_config.png"
        config = PipelineConfig(
            action=ActionType.RUN,
            number_of_frames=5,
            layout=AtlasLayout.HORIZONTAL_STRIP,
            output_path=out_png,
            fps=15,
            ground_alignment=True,
            squash_stretch=True,
            export_gif=True,
            export_json=True,
        )

        pipeline = ActionSpritePipeline()
        result = pipeline.generate(input_image=fox_image_path, config=config)

        assert result.atlas_path == out_png
        assert len(result.frames) == 5
        assert result.atlas.fps == 15

    def test_pipeline_with_custom_frame_size(
        self, fox_image_path: Path, test_output_dir: Path
    ):
        out_png = test_output_dir / "fox_scaled.png"
        pipeline = ActionSpritePipeline()
        result = pipeline.generate(
            input_image=fox_image_path,
            action=ActionType.RUN,
            number_of_frames=4,
            frame_size=(256, 256),
            output_path=out_png,
        )

        with Image.open(result.atlas_path) as img:
            assert img.size == (4 * 256, 256)

    def test_pipeline_with_edge_refinement(
        self, fox_image_path: Path, test_output_dir: Path, mock_pyreback_bridge: PyReBackBridge
    ):
        out_png = test_output_dir / "fox_refined.png"
        pipeline = ActionSpritePipeline(pyreback_bridge=mock_pyreback_bridge)
        result = pipeline.generate(
            input_image=fox_image_path,
            action=ActionType.RUN,
            number_of_frames=4,
            output_path=out_png,
            refine_edges=True,
        )

        assert result.atlas_path.exists()
        assert len(result.frames) == 4


# ============================================================================
# 6. In-Memory Inputs & Callable Interface
# ============================================================================

class TestPipelineInMemoryAndCallables:
    """Tests in-memory PIL/numpy inputs, pipeline callable syntax, and auto-path naming."""

    def test_pipeline_with_pil_image_input(
        self, fox_image_path: Path, test_output_dir: Path
    ):
        with Image.open(fox_image_path) as img:
            pil_img = img.copy()

        out_png = test_output_dir / "from_pil.png"
        pipeline = ActionSpritePipeline()
        result = pipeline(
            input_image=pil_img,
            action="run",
            number_of_frames=4,
            output_path=out_png,
        )

        assert result.atlas_path == out_png
        assert result.atlas_path.exists()

    def test_pipeline_with_numpy_array_input(
        self, fox_image_path: Path, test_output_dir: Path
    ):
        with Image.open(fox_image_path) as img:
            arr = np.array(img)

        out_png = test_output_dir / "from_numpy.png"
        pipeline = ActionSpritePipeline()
        result = pipeline.run(
            input_image=arr,
            action="jump",
            number_of_frames=4,
            output_path=out_png,
        )

        assert result.atlas_path == out_png
        assert result.atlas_path.exists()

    def test_pipeline_auto_output_path(
        self, fox_image_path: Path, monkeypatch, tmp_path: Path
    ):
        """When output_path is None, pipeline creates default files in output/ directory."""
        monkeypatch.chdir(tmp_path)
        pipeline = ActionSpritePipeline()
        result = pipeline.generate(
            input_image=fox_image_path,
            action=ActionType.RUN,
            number_of_frames=4,
        )

        assert result.atlas_path is not None
        assert result.atlas_path.exists()
        assert "fox_after_run" in result.atlas_path.name


# ============================================================================
# 7. Error Handling & Validation
# ============================================================================

class TestPipelineErrorHandling:
    """Tests error boundaries and input validation."""

    def test_nonexistent_input_image_raises_error(self, test_output_dir: Path):
        pipeline = ActionSpritePipeline()
        with pytest.raises((FileNotFoundError, ConfigurationError)):
            pipeline.generate(
                input_image="nonexistent_image_12345.png",
                output_path=test_output_dir / "test.png",
            )

    def test_invalid_number_of_frames_raises_error(
        self, fox_image_path: Path, test_output_dir: Path
    ):
        pipeline = ActionSpritePipeline()
        with pytest.raises((KinematicError, ValueError)):
            pipeline.generate(
                input_image=fox_image_path,
                number_of_frames=1,
                output_path=test_output_dir / "test.png",
            )

"""Integration tests for Phase 9: Command-Line Interface (CLI).

Tests the pyactionsprite CLI using Click's CliRunner:
- Help screens and version display (--help, -h, --version).
- Argument validation and error handling (missing input, nonexistent file, invalid action, frames, layout, manifest, fps).
- Single file execution with diverse options (--action, --frames, --layout, --manifest, --squash, --anchor, --fps, --output).
- Multi-engine manifest adapters and layout variants.
- Export flags (--export-frames, --export-gif, --export-json).
- Auto-naming of output files when --output is omitted.
- Batch processing mode (directory input, wildcard glob pattern, --batch flag).
- Rich progress display and quiet mode (--quiet, -q).
- Module execution entry point (__main__.py).
"""

import json
from pathlib import Path
from typing import Generator
import numpy as np
import pytest
from PIL import Image
from click.testing import CliRunner

from py_action_sprite.cli.main import cli, main


BENCHMARK_FOX_PATH = Path("examples/fox_after.png").resolve()


@pytest.fixture(scope="session")
def fox_image_path() -> Path:
    """Ensure benchmark asset exists and return its path."""
    assert BENCHMARK_FOX_PATH.exists(), f"Benchmark asset missing at {BENCHMARK_FOX_PATH}"
    return BENCHMARK_FOX_PATH


@pytest.fixture
def test_output_dir(tmp_path: Path) -> Path:
    """Temporary directory for output files during CLI tests."""
    out = tmp_path / "cli_output"
    out.mkdir(parents=True, exist_ok=True)
    return out


@pytest.fixture
def runner() -> CliRunner:
    """Click CliRunner instance for testing."""
    return CliRunner()


@pytest.fixture
def synthetic_character_path(tmp_path: Path) -> Path:
    """Generate a clean synthetic RGBA character image for fast testing."""
    img_path = tmp_path / "synthetic_hero.png"
    arr = np.zeros((120, 80, 4), dtype=np.uint8)
    # Head
    arr[10:35, 25:55, :] = [255, 200, 150, 255]
    # Torso
    arr[35:75, 20:60, :] = [50, 100, 220, 255]
    # Legs
    arr[75:110, 25:38, :] = [30, 30, 80, 255]
    arr[75:110, 42:55, :] = [30, 30, 80, 255]
    img = Image.fromarray(arr, mode="RGBA")
    img.save(img_path)
    return img_path


# ============================================================================
# 1. Help & Information Flags
# ============================================================================

class TestCliHelpAndVersion:
    """Test CLI help screen, version display, and argument metadata."""

    def test_cli_help_flag(self, runner: CliRunner):
        """Verify --help and -h display usage and available options."""
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "pyactionsprite" in result.output.lower() or "usage" in result.output.lower()
        assert "--input" in result.output or "-i" in result.output
        assert "--action" in result.output or "-a" in result.output
        assert "--frames" in result.output or "-n" in result.output
        assert "--layout" in result.output or "-l" in result.output
        assert "--manifest" in result.output or "-m" in result.output
        assert "--squash" in result.output
        assert "--anchor" in result.output
        assert "--fps" in result.output
        assert "--output" in result.output or "-o" in result.output

    def test_cli_short_help_flag(self, runner: CliRunner):
        """Verify -h also invokes help."""
        result = runner.invoke(cli, ["-h"])
        assert result.exit_code == 0
        assert "--input" in result.output or "-i" in result.output

    def test_cli_version_flag(self, runner: CliRunner):
        """Verify --version displays the package version."""
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output


# ============================================================================
# 2. Argument Validation & Error Handling
# ============================================================================

class TestCliValidationErrors:
    """Test defensive validation for missing or invalid parameters."""

    def test_missing_input_parameter(self, runner: CliRunner):
        """Verify error when --input / -i is omitted."""
        result = runner.invoke(cli, ["--action", "run"])
        assert result.exit_code != 0
        assert "Missing" in result.output or "required" in result.output.lower() or "input" in result.output.lower()

    def test_nonexistent_input_file(self, runner: CliRunner):
        """Verify error when input image file does not exist."""
        result = runner.invoke(cli, ["--input", "does_not_exist_file_xyz.png"])
        assert result.exit_code != 0
        assert "not found" in result.output.lower() or "does not exist" in result.output.lower() or "error" in result.output.lower()

    def test_invalid_action_choice(self, runner: CliRunner, synthetic_character_path: Path):
        """Verify error when an unsupported action name is supplied."""
        result = runner.invoke(cli, [
            "--input", str(synthetic_character_path),
            "--action", "fly_in_space",
        ])
        assert result.exit_code != 0
        assert "action" in result.output.lower() or "invalid" in result.output.lower()

    def test_invalid_frames_range(self, runner: CliRunner, synthetic_character_path: Path):
        """Verify error when number of frames is outside [2, 64]."""
        # Test N < 2
        res1 = runner.invoke(cli, [
            "--input", str(synthetic_character_path),
            "--frames", "1",
        ])
        assert res1.exit_code != 0
        assert "frames" in res1.output.lower() or "between" in res1.output.lower() or "invalid" in res1.output.lower()

        # Test N > 64
        res2 = runner.invoke(cli, [
            "--input", str(synthetic_character_path),
            "--frames", "100",
        ])
        assert res2.exit_code != 0

    def test_invalid_layout_choice(self, runner: CliRunner, synthetic_character_path: Path):
        """Verify error on unsupported atlas layout."""
        result = runner.invoke(cli, [
            "--input", str(synthetic_character_path),
            "--layout", "concentric_spiral",
        ])
        assert result.exit_code != 0
        assert "layout" in result.output.lower() or "invalid" in result.output.lower()

    def test_invalid_manifest_choice(self, runner: CliRunner, synthetic_character_path: Path):
        """Verify error on unsupported manifest format."""
        result = runner.invoke(cli, [
            "--input", str(synthetic_character_path),
            "--manifest", "unreal_engine_uasset",
        ])
        assert result.exit_code != 0
        assert "manifest" in result.output.lower() or "invalid" in result.output.lower()

    def test_invalid_fps_range(self, runner: CliRunner, synthetic_character_path: Path):
        """Verify error when FPS is outside [1, 60]."""
        result = runner.invoke(cli, [
            "--input", str(synthetic_character_path),
            "--fps", "0",
        ])
        assert result.exit_code != 0


# ============================================================================
# 3. Single File Execution (End-to-End)
# ============================================================================

class TestCliSingleFileExecution:
    """Test generating sprite sheets and assets from single character inputs."""

    def test_cli_basic_run_cycle(
        self, runner: CliRunner, fox_image_path: Path, test_output_dir: Path
    ):
        """Test default run cycle: 8 frames, horizontal strip, output files generated."""
        out_atlas = test_output_dir / "fox_run_cli.png"
        result = runner.invoke(cli, [
            "--input", str(fox_image_path),
            "--action", "run",
            "--frames", "8",
            "--output", str(out_atlas),
        ])
        assert result.exit_code == 0, f"CLI failed with: {result.output}"
        assert out_atlas.exists()
        # Verify JSON manifest companion
        out_json = out_atlas.with_suffix(".json")
        assert out_json.exists()
        with open(out_json, "r", encoding="utf-8") as f:
            manifest_data = json.load(f)
        assert "frames" in manifest_data or "meta" in manifest_data

        # Verify GIF companion
        out_gif = out_atlas.with_suffix(".gif")
        assert out_gif.exists()

    def test_cli_jump_action_with_grid_and_godot(
        self, runner: CliRunner, fox_image_path: Path, test_output_dir: Path
    ):
        """Test jump action with 6 frames, grid layout, godot manifest, squash enabled."""
        out_atlas = test_output_dir / "fox_jump_grid.png"
        result = runner.invoke(cli, [
            "-i", str(fox_image_path),
            "-a", "jump",
            "-n", "6",
            "-l", "grid",
            "-m", "godot",
            "--squash",
            "--anchor",
            "-o", str(out_atlas),
        ])
        assert result.exit_code == 0, f"CLI failed with: {result.output}"
        assert out_atlas.exists()
        out_json = out_atlas.with_suffix(".json")
        assert out_json.exists()
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data.get("format") == "Godot 4 SpriteFrames" or "animations" in data

    def test_cli_manifest_format_alias(
        self, runner: CliRunner, synthetic_character_path: Path, test_output_dir: Path
    ):
        """Verify --manifest-format flag acts as an alias to --manifest."""
        out_atlas = test_output_dir / "hero_unity.png"
        result = runner.invoke(cli, [
            "--input", str(synthetic_character_path),
            "--action", "walk",
            "--frames", "4",
            "--manifest-format", "unity",
            "--output", str(out_atlas),
        ])
        assert result.exit_code == 0
        assert out_atlas.exists()
        out_json = out_atlas.with_suffix(".json")
        assert out_json.exists()
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert "textures" in data or "sprites" in data or "format" in data

    def test_cli_phaser_manifest(
        self, runner: CliRunner, synthetic_character_path: Path, test_output_dir: Path
    ):
        """Verify phaser manifest format export."""
        out_atlas = test_output_dir / "hero_phaser.png"
        result = runner.invoke(cli, [
            "-i", str(synthetic_character_path),
            "-a", "idle",
            "-n", "4",
            "-m", "phaser",
            "-o", str(out_atlas),
        ])
        assert result.exit_code == 0
        assert out_atlas.exists()
        out_json = out_atlas.with_suffix(".json")
        assert out_json.exists()
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert "frames" in data and "meta" in data

    def test_cli_export_frames_flag(
        self, runner: CliRunner, synthetic_character_path: Path, test_output_dir: Path
    ):
        """Verify --export-frames dumps individual frame PNGs."""
        out_atlas = test_output_dir / "frames_export" / "hero_anim.png"
        result = runner.invoke(cli, [
            "-i", str(synthetic_character_path),
            "-a", "attack",
            "-n", "4",
            "--export-frames",
            "-o", str(out_atlas),
        ])
        assert result.exit_code == 0
        assert out_atlas.exists()
        # Individual frames should be in a frames subdirectory
        frames_dir = out_atlas.parent / f"{out_atlas.stem}_frames"
        assert frames_dir.exists()
        frame_files = list(frames_dir.glob("*.png"))
        assert len(frame_files) == 4

    def test_cli_no_gif_and_no_json_flags(
        self, runner: CliRunner, synthetic_character_path: Path, test_output_dir: Path
    ):
        """Verify --no-export-gif and --no-export-json suppress companion files."""
        out_atlas = test_output_dir / "hero_minimal.png"
        result = runner.invoke(cli, [
            "-i", str(synthetic_character_path),
            "-a", "walk",
            "-n", "4",
            "--no-export-gif",
            "--no-export-json",
            "-o", str(out_atlas),
        ])
        assert result.exit_code == 0
        assert out_atlas.exists()
        assert not out_atlas.with_suffix(".gif").exists()
        assert not out_atlas.with_suffix(".json").exists()

    def test_cli_auto_output_path(
        self,
        runner: CliRunner,
        tmp_path: Path,
        synthetic_character_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Verify that when --output is omitted, output defaults to <stem>_<action>_atlas.png."""
        monkeypatch.chdir(tmp_path)
        local_char = tmp_path / "hero.png"
        local_char.write_bytes(synthetic_character_path.read_bytes())

        result = runner.invoke(cli, [
            "--input", "hero.png",
            "--action", "run",
            "--frames", "4",
        ])
        assert result.exit_code == 0
        default_out = tmp_path / "hero_run_atlas.png"
        assert default_out.exists()

    def test_cli_quiet_mode(
        self, runner: CliRunner, synthetic_character_path: Path, test_output_dir: Path
    ):
        """Verify --quiet / -q suppresses console headers and info output."""
        out_atlas = test_output_dir / "hero_quiet.png"
        result = runner.invoke(cli, [
            "-i", str(synthetic_character_path),
            "-a", "run",
            "-n", "4",
            "--quiet",
            "-o", str(out_atlas),
        ])
        assert result.exit_code == 0
        assert out_atlas.exists()
        # In quiet mode, stdout should be minimal or empty
        assert len(result.output.strip().splitlines()) <= 2


# ============================================================================
# 4. Batch Processing Mode
# ============================================================================

class TestCliBatchProcessing:
    """Test batch processing across directories or multiple file inputs."""

    def test_batch_processing_directory(
        self, runner: CliRunner, tmp_path: Path, test_output_dir: Path
    ):
        """Verify processing an entire directory of character images in batch."""
        batch_input_dir = tmp_path / "batch_characters"
        batch_input_dir.mkdir(parents=True, exist_ok=True)

        # Create 2 character images
        for name in ["char_a", "char_b"]:
            arr = np.zeros((100, 60, 4), dtype=np.uint8)
            arr[20:80, 15:45, :] = [200, 100, 50, 255]
            img = Image.fromarray(arr, mode="RGBA")
            img.save(batch_input_dir / f"{name}.png")

        result = runner.invoke(cli, [
            "--input", str(batch_input_dir),
            "--action", "idle",
            "--frames", "4",
            "--output", str(test_output_dir),
        ])
        assert result.exit_code == 0, f"Batch run failed: {result.output}"
        # Both outputs should exist in output directory
        assert (test_output_dir / "char_a_idle_atlas.png").exists()
        assert (test_output_dir / "char_b_idle_atlas.png").exists()

    def test_batch_flag_with_wildcard_glob(
        self, runner: CliRunner, tmp_path: Path, test_output_dir: Path
    ):
        """Verify --batch flag with glob pattern input."""
        batch_dir = tmp_path / "glob_characters"
        batch_dir.mkdir(parents=True, exist_ok=True)

        for i in range(2):
            arr = np.zeros((100, 60, 4), dtype=np.uint8)
            arr[20:80, 15:45, :] = [100, 200, 50, 255]
            img = Image.fromarray(arr, mode="RGBA")
            img.save(batch_dir / f"fighter_{i}.png")

        pattern = str(batch_dir / "*.png")
        result = runner.invoke(cli, [
            "--batch",
            "--input", pattern,
            "--action", "walk",
            "--frames", "4",
            "--output", str(test_output_dir),
        ])
        assert result.exit_code == 0
        assert (test_output_dir / "fighter_0_walk_atlas.png").exists()
        assert (test_output_dir / "fighter_1_walk_atlas.png").exists()

    def test_batch_empty_directory_error(
        self, runner: CliRunner, tmp_path: Path, test_output_dir: Path
    ):
        """Verify error when batch input directory contains no supported images."""
        empty_dir = tmp_path / "empty_dir"
        empty_dir.mkdir(parents=True, exist_ok=True)

        result = runner.invoke(cli, [
            "--input", str(empty_dir),
            "--action", "run",
            "--frames", "4",
            "--output", str(test_output_dir),
        ])
        assert result.exit_code != 0
        assert "no" in result.output.lower() or "found" in result.output.lower() or "empty" in result.output.lower()


# ============================================================================
# 5. Main Entrypoint & Invocation
# ============================================================================

class TestCliEntrypoint:
    """Test CLI main() callable entrypoint and python -m execution."""

    def test_main_callable(self):
        """Verify main is a callable function."""
        assert callable(main)

    def test_python_m_module_execution(self):
        """Verify python -m py_action_sprite execution via subprocess."""
        import subprocess
        import sys

        res = subprocess.run(
            [sys.executable, "-m", "py_action_sprite", "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.returncode == 0
        assert "0.1.0" in res.stdout

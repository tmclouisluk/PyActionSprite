"""Unit tests for PyReBackBridge (Phase 2)."""

from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from PIL import Image

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.exceptions import PyReBackBridgeError
from py_action_sprite.domain.models import Frame
from py_action_sprite.core.postprocess.pyreback_bridge import (
    PyReBackBridge,
    refine_frame_edges,
    remove_input_background,
)
from py_remove_background.domain.enums import AlignmentMode
from py_remove_background.domain.models import EdgeRefineConfig, ProcessConfig


@pytest.fixture
def sample_rgba_image() -> Image.Image:
    """Create a simple synthetic RGBA image with an opaque center and transparent border."""
    img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    # Draw a 40x40 red square in the center
    for y in range(30, 70):
        for x in range(30, 70):
            img.putpixel((x, y), (255, 0, 0, 255))
    return img


@pytest.fixture
def sample_rgba_array(sample_rgba_image: Image.Image) -> np.ndarray:
    """Numpy array version of sample RGBA image."""
    return np.array(sample_rgba_image)


@pytest.fixture
def fox_image_path() -> Path:
    """Path to the benchmark fox character image."""
    return Path("examples/fox_after.png")


class TestPyReBackBridgeInitialization:
    """Tests for PyReBackBridge constructor and component wiring."""

    def test_default_initialization(self):
        bridge = PyReBackBridge()
        assert bridge.pipeline is not None
        assert bridge.edge_refiner is not None
        assert bridge.compositor is not None

    def test_mock_initialization(self):
        bridge = PyReBackBridge(use_mock=True)
        assert bridge.pipeline is not None
        assert bridge.use_mock is True

    def test_custom_components_injection(self):
        mock_pipeline = MagicMock()
        mock_refiner = MagicMock()
        mock_compositor = MagicMock()

        bridge = PyReBackBridge(
            pipeline=mock_pipeline,
            edge_refiner=mock_refiner,
            compositor=mock_compositor,
        )
        assert bridge.pipeline is mock_pipeline
        assert bridge.edge_refiner is mock_refiner
        assert bridge.compositor is mock_compositor


class TestPyReBackBridgeRemoveBackground:
    """Tests for remove_input_background method."""

    def test_remove_background_with_mock_pipeline_pil(self, sample_rgba_image: Image.Image):
        bridge = PyReBackBridge(use_mock=True)
        result = bridge.remove_input_background(sample_rgba_image)

        assert isinstance(result, Image.Image)
        assert result.mode == "RGBA"
        assert result.size == (400, 600)  # Default target size in ProcessConfig

    def test_remove_background_with_numpy_array(self, sample_rgba_array: np.ndarray):
        bridge = PyReBackBridge(use_mock=True)
        result = bridge.remove_input_background(sample_rgba_array)

        assert isinstance(result, Image.Image)
        assert result.mode == "RGBA"

    def test_remove_background_with_file_path(self, fox_image_path: Path):
        bridge = PyReBackBridge(use_mock=True)
        result = bridge.remove_input_background(fox_image_path)

        assert isinstance(result, Image.Image)
        assert result.mode == "RGBA"

    def test_remove_background_custom_config(self, sample_rgba_image: Image.Image):
        bridge = PyReBackBridge(use_mock=True)
        cfg = ProcessConfig(target_size=(256, 256), anti_edge=True)
        result = bridge.remove_input_background(sample_rgba_image, config=cfg)

        assert result.size == (256, 256)

    def test_remove_background_kwargs_override(self, sample_rgba_image: Image.Image):
        bridge = PyReBackBridge(use_mock=True)
        result = bridge.remove_input_background(sample_rgba_image, target_size=(128, 128))

        assert result.size == (128, 128)

    def test_remove_background_error_wraps_in_bridge_error(self):
        bridge = PyReBackBridge(use_mock=True)
        # Pass completely invalid input to trigger error
        with pytest.raises(PyReBackBridgeError):
            bridge.remove_input_background("non_existent_file_path_12345.png")


class TestPyReBackBridgeRefineEdges:
    """Tests for refine_frame_edges method."""

    def test_refine_edges_with_pil_image(self, sample_rgba_image: Image.Image):
        bridge = PyReBackBridge()
        result = bridge.refine_frame_edges(
            sample_rgba_image,
            smooth_radius=2.0,
            trim_pixels=1,
            decontaminate=True,
        )

        assert isinstance(result, Image.Image)
        assert result.mode == "RGBA"
        assert result.size == sample_rgba_image.size

    def test_refine_edges_with_numpy_array(self, sample_rgba_array: np.ndarray):
        bridge = PyReBackBridge()
        result = bridge.refine_frame_edges(
            sample_rgba_array,
            smooth_radius=1.5,
            trim_pixels=1,
            decontaminate=True,
        )

        assert isinstance(result, np.ndarray)
        assert result.shape == sample_rgba_array.shape
        assert result.dtype == np.uint8

    def test_refine_edges_with_frame_model(self, sample_rgba_image: Image.Image):
        bridge = PyReBackBridge()
        frame = Frame(
            index=3,
            image=sample_rgba_image,
            bbox=(30, 30, 69, 69),
            anchor_offset=(1.0, 2.0),
            duration_ms=83.33,
        )

        refined_frame = bridge.refine_frame_edges(frame)

        assert isinstance(refined_frame, Frame)
        assert refined_frame.index == 3
        assert refined_frame.anchor_offset == (1.0, 2.0)
        assert refined_frame.duration_ms == 83.33
        assert isinstance(refined_frame.image, Image.Image)
        assert refined_frame.size == frame.size

    def test_refine_edges_with_edge_refine_config(self, sample_rgba_image: Image.Image):
        bridge = PyReBackBridge()
        config = EdgeRefineConfig(
            enabled=True,
            feather_radius=2.0,
            erode_size=1,
            color_decontaminate=True,
        )
        result = bridge.refine_frame_edges(sample_rgba_image, config=config)

        assert isinstance(result, Image.Image)
        assert result.size == sample_rgba_image.size

    def test_refine_edges_real_fox_image(self, fox_image_path: Path):
        fox_img = Image.open(fox_image_path)
        bridge = PyReBackBridge()
        refined = bridge.refine_frame_edges(fox_img)

        assert isinstance(refined, Image.Image)
        assert refined.size == fox_img.size
        assert refined.mode == "RGBA"

    def test_refine_edges_invalid_type_raises_bridge_error(self):
        bridge = PyReBackBridge()
        with pytest.raises(PyReBackBridgeError):
            bridge.refine_frame_edges("not_an_image")


class TestPyReBackBridgeCompositorAndBoundingBox:
    """Tests for compositor and bounding box utility methods."""

    def test_detect_bounding_box(self, sample_rgba_image: Image.Image):
        bridge = PyReBackBridge()
        bbox = bridge.detect_bounding_box(sample_rgba_image)

        assert bbox == (30, 30, 69, 69)

    def test_detect_bounding_box_empty_returns_none(self):
        empty_img = Image.new("RGBA", (50, 50), (0, 0, 0, 0))
        bridge = PyReBackBridge()
        bbox = bridge.detect_bounding_box(empty_img)

        assert bbox is None

    def test_compose_on_canvas_pil(self, sample_rgba_image: Image.Image):
        bridge = PyReBackBridge()
        canvas = bridge.compose_on_canvas(
            sample_rgba_image,
            target_size=(200, 200),
            alignment=AlignmentMode.BOTTOM,
            margin=15,
        )

        assert isinstance(canvas, Image.Image)
        assert canvas.size == (200, 200)
        assert canvas.mode == "RGBA"

    def test_compose_on_canvas_frame(self, sample_rgba_image: Image.Image):
        bridge = PyReBackBridge()
        frame = Frame(index=0, image=sample_rgba_image)
        result_frame = bridge.compose_on_canvas(
            frame,
            target_size=(150, 150),
            alignment=AlignmentMode.CENTER,
        )

        assert isinstance(result_frame, Frame)
        assert result_frame.size == (150, 150)
        assert result_frame.index == 0


class TestPyReBackBridgeStandaloneFunctions:
    """Tests for standalone module functions."""

    def test_standalone_remove_input_background(self, sample_rgba_image: Image.Image):
        result = remove_input_background(sample_rgba_image, use_mock=True)
        assert isinstance(result, Image.Image)
        assert result.mode == "RGBA"

    def test_standalone_refine_frame_edges(self, sample_rgba_image: Image.Image):
        result = refine_frame_edges(sample_rgba_image, smooth_radius=1.0)
        assert isinstance(result, Image.Image)
        assert result.mode == "RGBA"

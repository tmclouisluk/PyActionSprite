"""Unit tests for Neural TPSMM Motion Model via ONNX Runtime (Phase 4)."""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch

from py_action_sprite.domain.models import Frame, PoseTransform, RigModel
from py_action_sprite.core.engines.base import IAnimationEngine
from py_action_sprite.core.engines.neural_tps import (
    ModelNotFoundError,
    NeuralWarpingEngine,
    TPSConfig,
    TPSModelManager,
)


@pytest.fixture
def sample_rgba_image():
    """Create a sample 256x256 RGBA image."""
    img = np.zeros((256, 256, 4), dtype=np.uint8)
    # Red circle in center
    import cv2
    cv2.circle(img, (128, 128), 50, (255, 0, 0, 255), -1)
    return img


class TestNeuralWarpingEngine:
    """Test suite for NeuralWarpingEngine ONNX TPSMM pipeline."""

    def test_engine_interface_contract(self):
        """Verify NeuralWarpingEngine satisfies the IAnimationEngine interface."""
        engine = NeuralWarpingEngine()
        assert isinstance(engine, IAnimationEngine)
        assert engine.name == "neural_tps"

    def test_tps_config_and_model_manager(self, tmp_path):
        """Verify TPSConfig and model manager resolve paths and identify missing models."""
        config = TPSConfig(model_dir=tmp_path / "tpsmm")
        manager = TPSModelManager(config=config)

        assert not manager.models_exist()
        assert manager.kp_detector_path == tmp_path / "tpsmm" / "kp_detector.onnx"
        assert manager.generator_path == tmp_path / "tpsmm" / "inpainting_generator.onnx"

    def test_missing_models_raises_informative_error(self, tmp_path, sample_rgba_image):
        """Verify that attempting inference without model weights raises ModelNotFoundError."""
        config = TPSConfig(model_dir=tmp_path / "empty_models", auto_download=False)
        engine = NeuralWarpingEngine(config=config)

        with pytest.raises(ModelNotFoundError) as exc_info:
            engine.render_frame(
                image=sample_rgba_image,
                rig=RigModel(keypoints={}),
                pose=PoseTransform(phase=0.0),
            )
        assert "kp_detector.onnx" in str(exc_info.value) or "models" in str(exc_info.value)

    def test_input_preprocessing_and_normalization(self, sample_rgba_image):
        """Verify preprocessing converts arbitrary image shapes to (1, 3, 256, 256) NCHW float32."""
        engine = NeuralWarpingEngine()
        tensor, pad_info = engine.preprocess_image(sample_rgba_image, target_size=(256, 256))

        assert tensor.shape == (1, 3, 256, 256)
        assert tensor.dtype == np.float32
        assert 0.0 <= np.min(tensor) <= np.max(tensor) <= 1.0
        assert "pad" in pad_info
        assert "orig_shape" in pad_info

    def test_mock_onnx_inference_and_postprocessing(self, sample_rgba_image):
        """Verify complete inference flow with mocked ONNX runtime sessions."""
        engine = NeuralWarpingEngine()

        # Mock kp_detector session returning dummy keypoints (1, 10, 2)
        mock_kp_session = MagicMock()
        mock_kp_session.run.return_value = [
            np.zeros((1, 10, 2), dtype=np.float32),  # value
            np.tile(np.eye(2, dtype=np.float32), (1, 10, 1, 1)),  # jacobian
        ]

        # Mock generator session returning dummy RGB tensor (1, 3, 256, 256)
        dummy_rgb = np.full((1, 3, 256, 256), 0.5, dtype=np.float32)
        mock_gen_session = MagicMock()
        mock_gen_session.run.return_value = [dummy_rgb]

        engine._kp_session = mock_kp_session
        engine._generator_session = mock_gen_session
        engine._is_loaded = True

        pose = PoseTransform(
            phase=0.5,
            joint_rotations={"left_hip": 20.0, "right_hip": -20.0},
            root_offset=(0.0, -2.0),
        )

        frame = engine.render_frame(
            image=sample_rgba_image,
            rig=RigModel(keypoints={}),
            pose=pose,
            frame_index=0,
            duration_ms=83.33,
        )

        assert isinstance(frame, Frame)
        assert frame.index == 0
        assert frame.width == sample_rgba_image.shape[1]
        assert frame.height == sample_rgba_image.shape[0]

        frame_np = frame.to_numpy()
        assert frame_np.shape == sample_rgba_image.shape
        assert frame_np.dtype == np.uint8

    def test_render_animation_with_mock_sessions(self, sample_rgba_image):
        """Verify render_animation generates N frames with mocked sessions."""
        engine = NeuralWarpingEngine()

        # Mock sessions
        mock_kp_session = MagicMock()
        mock_kp_session.run.return_value = [
            np.zeros((1, 10, 2), dtype=np.float32),
            np.tile(np.eye(2, dtype=np.float32), (1, 10, 1, 1)),
        ]
        mock_gen_session = MagicMock()
        mock_gen_session.run.return_value = [np.full((1, 3, 256, 256), 0.8, dtype=np.float32)]

        engine._kp_session = mock_kp_session
        engine._generator_session = mock_gen_session
        engine._is_loaded = True

        frames = engine.render_animation(
            image=sample_rgba_image,
            action="run",
            number_of_frames=4,
            fps=12,
        )

        assert len(frames) == 4
        for i, f in enumerate(frames):
            assert f.index == i
            assert pytest.approx(f.duration_ms, 0.1) == 1000.0 / 12.0

    def test_real_onnx_model_inference_when_present(self, sample_rgba_image):
        """Verify real ONNX runtime inference without input name or feed mismatches."""
        manager = TPSModelManager()
        if not manager.models_exist():
            pytest.skip("TPSMM ONNX models not downloaded locally in cache.")

        engine = NeuralWarpingEngine()
        pose = PoseTransform(
            phase=0.5,
            joint_rotations={"left_hip": 15.0, "right_hip": -15.0},
            root_offset=(2.0, -1.0),
        )

        frame = engine.render_frame(
            image=sample_rgba_image,
            rig=RigModel(keypoints={}),
            pose=pose,
            frame_index=0,
            duration_ms=83.33,
        )

        assert isinstance(frame, Frame)
        assert frame.width == sample_rgba_image.shape[1]
        assert frame.height == sample_rgba_image.shape[0]
        assert frame.image.shape == (256, 256, 4)
        assert frame.image.dtype == np.uint8

"""Unit tests for ComfyUI animation engine backend (Phase 3)."""

from unittest.mock import MagicMock, patch
import numpy as np
from PIL import Image
import pytest

from py_action_sprite.core.actions.run import RunCycleAction
from py_action_sprite.core.engines.base import IAnimationEngine
from py_action_sprite.core.engines.comfyui.client import ComfyUIClient
from py_action_sprite.core.engines.comfyui.engine import ComfyUIEngine
from py_action_sprite.core.engines.factory import EngineFactory
from py_action_sprite.core.postprocess.pyreback_bridge import PyReBackBridge
from py_action_sprite.domain.enums import ActionType, EngineType
from py_action_sprite.domain.exceptions import ComfyUIError
from py_action_sprite.domain.models import Bone, ComfyUIConfig, Frame, Keypoint, PoseTransform, RigModel


@pytest.fixture
def sample_character_rgba():
    """Sample RGBA character image."""
    img = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    # Draw simple character block in center
    arr = np.zeros((128, 128, 4), dtype=np.uint8)
    arr[30:100, 40:90] = [200, 100, 50, 255]
    return Image.fromarray(arr)


@pytest.fixture
def mock_rig():
    """Minimal RigModel."""
    kps = {
        "head": Keypoint(name="head", x=64.0, y=30.0),
        "neck": Keypoint(name="neck", x=64.0, y=50.0),
        "pelvis": Keypoint(name="pelvis", x=64.0, y=80.0),
    }
    bones = [Bone(name="neck", parent_joint="neck", child_joint="head", length=20.0)]
    return RigModel(keypoints=kps, bones=bones, root_keypoint="pelvis", character_bbox=(40, 30, 50, 70))


def test_engine_name():
    """Verify ComfyUI engine reports correct identifier and implements IAnimationEngine."""
    engine = ComfyUIEngine()
    assert engine.name == "comfyui"
    assert isinstance(engine, IAnimationEngine)


def test_engine_type_enum():
    """Verify EngineType enum includes COMFYUI."""
    assert EngineType.COMFYUI.value == "comfyui"
    assert EngineType.from_str("comfyui") == EngineType.COMFYUI
    assert EngineType.from_str("COMFYUI") == EngineType.COMFYUI


def test_engine_factory_registration():
    """Verify EngineFactory creates ComfyUIEngine for 'comfyui'."""
    engine = EngineFactory.create_engine(EngineType.COMFYUI)
    assert isinstance(engine, ComfyUIEngine)
    assert engine.name == "comfyui"

    engine_str = EngineFactory.create_engine("comfyui")
    assert isinstance(engine_str, ComfyUIEngine)

    engine_alias = EngineFactory.create_engine("sd")
    assert isinstance(engine_alias, ComfyUIEngine)


def test_deform_mesh(mock_rig):
    """Verify deform_mesh returns valid array without error."""
    engine = ComfyUIEngine()
    pose = PoseTransform(phase=0.5)
    res = engine.deform_mesh(mock_rig, pose)
    assert isinstance(res, np.ndarray)


def test_render_animation_invalid_frames(sample_character_rgba):
    """Verify render_animation rejects number_of_frames < 2."""
    engine = ComfyUIEngine()
    with pytest.raises(ValueError, match="number_of_frames must be >= 2"):
        engine.render_animation(sample_character_rgba, action="run", number_of_frames=1)


def test_render_animation_server_offline(sample_character_rgba, mock_rig):
    """Verify clear diagnostic ComfyUIError is raised when ComfyUI server is offline."""
    mock_client = MagicMock(spec=ComfyUIClient)
    mock_client.check_health.return_value = False
    mock_client.base_url = "http://127.0.0.1:8188"
    engine = ComfyUIEngine(client=mock_client)

    with pytest.raises(ComfyUIError, match="Could not connect to ComfyUI at 'http://127.0.0.1:8188'"):
        engine.render_animation(sample_character_rgba, action="run", number_of_frames=4, rig=mock_rig)



def test_render_animation_success(sample_character_rgba, mock_rig):
    """Verify complete render_animation workflow with mocked client and bridge."""
    mock_client = MagicMock(spec=ComfyUIClient)
    mock_client.upload_image.side_effect = ["uploaded_ref.png", "uploaded_strip.png"]

    # Mock generated strip: 4 frames of 128x128 = 128x512 RGB (solid green background)
    generated_strip = np.full((128, 512, 3), (0, 255, 0), dtype=np.uint8)
    for k in range(4):
        # Draw fake character in each cell
        generated_strip[30:100, k * 128 + 40 : k * 128 + 90] = [220, 80, 40]
    
    # Return PNG bytes of the generated strip
    import io
    buf = io.BytesIO()
    Image.fromarray(generated_strip, mode="RGB").save(buf, format="PNG")
    mock_client.generate_and_fetch.return_value = buf.getvalue()

    # Mock PyReBackBridge
    mock_bridge = MagicMock(spec=PyReBackBridge)
    def mock_remove_bg(cell_img, **kwargs):
        # Return RGBA image of same size
        return Image.new("RGBA", (128, 128), (220, 80, 40, 255))
    mock_bridge.remove_input_background.side_effect = mock_remove_bg

    config = ComfyUIConfig(server_address="127.0.0.1:8188", steps=15)
    engine = ComfyUIEngine(config=config, client=mock_client, pyreback_bridge=mock_bridge)

    frames = engine.render_animation(
        image=sample_character_rgba,
        action="run",
        number_of_frames=4,
        rig=mock_rig,
        canvas_size=(128, 128),
        fps=12,
    )

    assert len(frames) == 4
    for k, f in enumerate(frames):
        assert isinstance(f, Frame)
        assert f.index == k
        assert f.image.shape == (128, 128, 4)
        assert abs(f.duration_ms - (1000.0 / 12)) < 0.01

    # Verify client interactions
    assert mock_client.upload_image.call_count == 2
    assert mock_client.generate_and_fetch.called
    assert mock_bridge.remove_input_background.call_count == 4


def test_render_animation_scales_large_resolution(mock_rig):
    """Verify large character canvas (e.g. 400x600) is scaled to multiples of 8 within target_cell_size."""
    large_img = Image.new("RGBA", (400, 600), (0, 0, 0, 0))
    mock_client = MagicMock(spec=ComfyUIClient)
    mock_client.upload_image.side_effect = ["uploaded_ref.png", "uploaded_strip.png"]

    # Target cell max = 192 -> scale = 192 / 600 = 0.32 -> diff_w = 128, diff_h = 192
    # Total width for 4 frames = 128 * 4 = 512, height = 192
    generated_strip = np.full((192, 512, 3), (0, 255, 0), dtype=np.uint8)
    import io
    buf = io.BytesIO()
    Image.fromarray(generated_strip, mode="RGB").save(buf, format="PNG")
    mock_client.generate_and_fetch.return_value = buf.getvalue()

    mock_bridge = MagicMock(spec=PyReBackBridge)
    mock_bridge.remove_input_background.return_value = Image.new("RGBA", (128, 192), (255, 0, 0, 255))

    config = ComfyUIConfig(target_cell_size=192)
    engine = ComfyUIEngine(config=config, client=mock_client, pyreback_bridge=mock_bridge)

    frames = engine.render_animation(
        image=large_img,
        action="run",
        number_of_frames=4,
        rig=mock_rig,
        canvas_size=(400, 600),
    )

    assert len(frames) == 4
    # Returned frames must be restored to requested canvas_size (400, 600)
    assert frames[0].image.shape == (600, 400, 4)


def test_render_frame_delegation(sample_character_rgba, mock_rig):
    """Verify render_frame delegates to render_animation."""
    engine = ComfyUIEngine()
    fake_frame = Frame(index=0, image=np.zeros((64, 64, 4), dtype=np.uint8), duration_ms=83.33)
    
    with patch.object(engine, "render_animation", return_value=[fake_frame, fake_frame]):
        frame = engine.render_frame(sample_character_rgba, mock_rig, PoseTransform(phase=0.0))
        assert frame.index == 0
        assert frame.image.shape == (64, 64, 4)

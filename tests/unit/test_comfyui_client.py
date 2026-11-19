"""Unit tests for ComfyUI API HTTP client (Phase 2)."""

import json
from unittest.mock import MagicMock, patch
import pytest

from py_action_sprite.core.engines.comfyui.client import ComfyUIClient
from py_action_sprite.domain.exceptions import ComfyUIError


def test_client_url_normalization():
    """Verify server URL is properly normalized with http scheme and no trailing slash."""
    client1 = ComfyUIClient("127.0.0.1:8188")
    assert client1.base_url == "http://127.0.0.1:8188"

    client2 = ComfyUIClient("http://127.0.0.1:8188/")
    assert client2.base_url == "http://127.0.0.1:8188"

    client3 = ComfyUIClient("https://remote.comfyui.server:8443")
    assert client3.base_url == "https://remote.comfyui.server:8443"


@patch("requests.get")
def test_check_health_online(mock_get):
    """Verify health check returns True when ComfyUI responds with 200."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_get.return_value = mock_resp

    client = ComfyUIClient("127.0.0.1:8188")
    assert client.check_health() is True
    mock_get.assert_called_once_with("http://127.0.0.1:8188/system_stats", timeout=3.0)


@patch("requests.get")
def test_check_health_offline(mock_get):
    """Verify health check returns False when server is unreachable."""
    mock_get.side_effect = Exception("Connection refused")

    client = ComfyUIClient("127.0.0.1:8188")
    assert client.check_health() is False


@patch("requests.post")
def test_upload_image(mock_post):
    """Verify image bytes upload via /upload/image."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"name": "uploaded_fox.png", "subfolder": "", "type": "input"}
    mock_post.return_value = mock_resp

    client = ComfyUIClient("127.0.0.1:8188")
    result = client.upload_image(b"fake_image_bytes", "fox.png")

    assert result == "uploaded_fox.png"
    assert mock_post.called
    call_args, call_kwargs = mock_post.call_args
    assert call_args[0] == "http://127.0.0.1:8188/upload/image"
    assert "files" in call_kwargs
    assert "data" in call_kwargs


@patch("requests.post")
def test_queue_prompt(mock_post):
    """Verify workflow submission via /prompt."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"prompt_id": "prompt-xyz-123", "number": 1}
    mock_post.return_value = mock_resp

    client = ComfyUIClient("127.0.0.1:8188")
    prompt_id = client.queue_prompt({"1": {"class_type": "KSampler"}})

    assert prompt_id == "prompt-xyz-123"
    assert mock_post.called
    call_args, call_kwargs = mock_post.call_args
    assert call_args[0] == "http://127.0.0.1:8188/prompt"


@patch("requests.get")
def test_get_history(mock_get):
    """Verify history lookup via /history/{prompt_id}."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"prompt-xyz-123": {"outputs": {"14": {"images": [{"filename": "out.png"}]}}}}
    mock_get.return_value = mock_resp

    client = ComfyUIClient("127.0.0.1:8188")
    history = client.get_history("prompt-xyz-123")

    assert "prompt-xyz-123" in history
    mock_get.assert_called_once_with("http://127.0.0.1:8188/history/prompt-xyz-123", timeout=10.0)


@patch("requests.get")
def test_get_image(mock_get):
    """Verify output image download via /view."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = b"\x89PNG\r\n\x1a\nfake_image_content"
    mock_get.return_value = mock_resp

    client = ComfyUIClient("127.0.0.1:8188")
    content = client.get_image(filename="out.png", subfolder="", folder_type="output")

    assert content == b"\x89PNG\r\n\x1a\nfake_image_content"
    assert mock_get.called
    call_args, call_kwargs = mock_get.call_args
    assert "http://127.0.0.1:8188/view" in call_args[0]
    assert call_kwargs["params"] == {"filename": "out.png", "subfolder": "", "type": "output"}


@patch("py_action_sprite.core.engines.comfyui.client.ComfyUIClient.get_image")
@patch("py_action_sprite.core.engines.comfyui.client.ComfyUIClient.wait_for_execution")
@patch("py_action_sprite.core.engines.comfyui.client.ComfyUIClient.queue_prompt")
def test_generate_and_fetch(mock_queue, mock_wait, mock_get_img):
    """Verify high-level generate_and_fetch orchestration."""
    mock_queue.return_value = "pid-1"
    mock_wait.return_value = {
        "outputs": {
            "14": {
                "images": [{"filename": "final_strip.png", "subfolder": "", "type": "output"}]
            }
        }
    }
    mock_get_img.return_value = b"image_data_here"

    client = ComfyUIClient("127.0.0.1:8188")
    image_bytes = client.generate_and_fetch({"workflow": "data"}, timeout=30.0)

    assert image_bytes == b"image_data_here"
    mock_queue.assert_called_once()
    mock_wait.assert_called_once_with("pid-1", timeout=30.0)
    mock_get_img.assert_called_once_with(filename="final_strip.png", subfolder="", folder_type="output")


@patch("py_action_sprite.core.engines.comfyui.client.ComfyUIClient.get_history")
def test_wait_for_execution_timeout(mock_get_history):
    """Verify ComfyUIError raised on execution timeout."""
    # Always return empty history (execution not finished)
    mock_get_history.return_value = {}

    client = ComfyUIClient("127.0.0.1:8188")
    with pytest.raises(ComfyUIError, match="timed out"):
        client.wait_for_execution("stalled-prompt", poll_interval=0.01, timeout=0.05)

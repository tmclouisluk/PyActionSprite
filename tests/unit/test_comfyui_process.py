"""Unit tests for ComfyUIManager process launcher and health manager."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from py_action_sprite.core.engines.comfyui.process import ComfyUIManager
from py_action_sprite.domain.exceptions import ComfyUIError


@pytest.fixture
def manager(tmp_path: Path):
    comfy_dir = tmp_path / "comfyui"
    comfy_dir.mkdir()
    (comfy_dir / "main.py").write_text("# mock main.py")
    return ComfyUIManager(comfy_dir=comfy_dir, base_url="http://127.0.0.1:8188")


def test_find_comfyui_dir_explicit(tmp_path: Path):
    comfy_dir = tmp_path / "comfyui"
    comfy_dir.mkdir()
    (comfy_dir / "main.py").write_text("")
    mgr = ComfyUIManager(comfy_dir=comfy_dir)
    assert mgr.find_comfyui_dir() == comfy_dir


def test_find_comfyui_dir_not_found(tmp_path: Path):
    mgr = ComfyUIManager(comfy_dir=tmp_path / "nonexistent")
    assert mgr.find_comfyui_dir() is None


def test_is_server_running_true(manager: ComfyUIManager):
    with patch("requests.get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_get.return_value = mock_resp

        assert manager.is_server_running() is True
        mock_get.assert_called_once_with("http://127.0.0.1:8188/system_stats", timeout=1.0)


def test_is_server_running_false_connection_error(manager: ComfyUIManager):
    with patch("requests.get", side_effect=requests.ConnectionError("Connection refused")):
        assert manager.is_server_running() is False


def test_start_server_already_running(manager: ComfyUIManager):
    with patch.object(manager, "is_server_running", return_value=True):
        with patch("subprocess.Popen") as mock_popen:
            res = manager.start_server(wait_ready=False)
            assert res is True
            mock_popen.assert_not_called()


def test_start_server_not_found_raises(tmp_path: Path):
    mgr = ComfyUIManager(comfy_dir=tmp_path / "nonexistent")
    with patch.object(mgr, "is_server_running", return_value=False):
        with pytest.raises(ComfyUIError, match="ComfyUI directory not found"):
            mgr.start_server(wait_ready=False)


def test_start_server_spawns_process(manager: ComfyUIManager):
    with patch.object(manager, "is_server_running", side_effect=[False, True]):
        with patch("subprocess.Popen") as mock_popen:
            mock_proc = MagicMock()
            mock_proc.poll.return_value = None
            mock_popen.return_value = mock_proc

            res = manager.start_server(lowvram=True, wait_ready=True, timeout=2.0)
            assert res is True
            assert manager.process is mock_proc

            # Verify subprocess call args
            cmd = mock_popen.call_args[0][0]
            assert "main.py" in cmd
            assert "--lowvram" in cmd
            assert "--port" in cmd
            assert "8188" in cmd


def test_stop_server(manager: ComfyUIManager):
    mock_proc = MagicMock()
    mock_proc.poll.return_value = None
    manager.process = mock_proc

    manager.stop_server()
    mock_proc.terminate.assert_called_once()
    assert manager.process is None


def test_context_manager(manager: ComfyUIManager):
    with patch.object(manager, "start_server", return_value=True) as mock_start:
        with patch.object(manager, "stop_server") as mock_stop:
            with manager:
                pass
            mock_start.assert_called_once()
            mock_stop.assert_called_once()

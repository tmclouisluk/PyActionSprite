"""ComfyUI process lifecycle manager.

Provides robust discovery, health checking, background launching, and graceful shutdown
of a local ComfyUI server instance.
"""

import atexit
import logging
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

from py_action_sprite.domain.exceptions import ComfyUIError

logger = logging.getLogger(__name__)


class ComfyUIManager:
    """Manages the lifecycle of a local ComfyUI server instance."""

    def __init__(
        self,
        comfy_dir: Path | str | None = None,
        base_url: str = "http://127.0.0.1:8188",
        python_exe: str | None = None,
    ) -> None:
        self.comfy_dir = Path(comfy_dir) if comfy_dir else None
        self.base_url = base_url.rstrip("/")
        self.python_exe = python_exe or sys.executable
        self.process: subprocess.Popen | None = None
        self._atexit_registered = False

    def find_comfyui_dir(self) -> Path | None:
        """Locate the ComfyUI directory containing main.py."""
        if self.comfy_dir is not None:
            if (self.comfy_dir / "main.py").is_file():
                return self.comfy_dir.resolve()
            return None

        # Default fallback candidates
        candidates = [
            Path.cwd() / "comfyui",
            Path(__file__).resolve().parents[4] / "comfyui",
        ]

        for cand in candidates:
            if (cand / "main.py").is_file():
                return cand.resolve()

        return None

    def is_server_running(self, timeout: float = 1.0) -> bool:
        """Check whether the ComfyUI server is actively responding."""
        try:
            resp = requests.get(f"{self.base_url}/system_stats", timeout=timeout)
            return resp.status_code == 200
        except Exception:
            return False

    def start_server(
        self,
        lowvram: bool = True,
        wait_ready: bool = True,
        timeout: float = 30.0,
        extra_args: list[str] | None = None,
    ) -> bool:
        """Start ComfyUI server in the background if not already running.

        Args:
            lowvram: Launch with --lowvram flag for GTX 1050 Ti VRAM management.
            wait_ready: Block until the /system_stats health check returns 200.
            timeout: Maximum seconds to wait for server to become ready.
            extra_args: Additional command line flags to pass to ComfyUI.

        Returns:
            True if the server is running and ready.

        Raises:
            ComfyUIError: If ComfyUI cannot be found or fails to start.
        """
        if self.is_server_running():
            logger.info("ComfyUI is already running at %s", self.base_url)
            return True

        resolved_dir = self.find_comfyui_dir()
        if not resolved_dir:
            raise ComfyUIError(
                f"ComfyUI directory not found. Please ensure ComfyUI is installed "
                f"or run scripts/setup_comfyui.py first."
            )

        parsed = urlparse(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8188

        cmd = [
            str(self.python_exe),
            "main.py",
            "--listen",
            str(host),
            "--port",
            str(port),
        ]
        if lowvram:
            cmd.append("--lowvram")
        if extra_args:
            cmd.extend(extra_args)

        logger.info("Launching ComfyUI server from %s: %s", resolved_dir, " ".join(cmd))
        try:
            self.process = subprocess.Popen(
                cmd,
                cwd=str(resolved_dir),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as e:
            raise ComfyUIError(f"Failed to spawn ComfyUI process: {e}") from e

        if not self._atexit_registered:
            atexit.register(self.stop_server)
            self._atexit_registered = True

        if wait_ready:
            start_time = time.time()
            while time.time() - start_time < timeout:
                if self.process.poll() is not None:
                    code = self.process.returncode
                    self.process = None
                    raise ComfyUIError(f"ComfyUI process exited prematurely with code {code}")
                if self.is_server_running(timeout=1.0):
                    logger.info("ComfyUI server is ready at %s", self.base_url)
                    return True
                time.sleep(0.5)

            # Timed out waiting for server
            raise ComfyUIError(
                f"Timed out after {timeout:.1f}s waiting for ComfyUI at {self.base_url}"
            )

        return True

    def stop_server(self) -> None:
        """Gracefully terminate the ComfyUI subprocess if started by this manager."""
        if self.process is not None:
            if self.process.poll() is None:
                logger.info("Stopping ComfyUI server...")
                try:
                    self.process.terminate()
                    self.process.wait(timeout=5.0)
                except Exception:
                    self.process.kill()
            self.process = None

    def __enter__(self) -> "ComfyUIManager":
        self.start_server()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop_server()

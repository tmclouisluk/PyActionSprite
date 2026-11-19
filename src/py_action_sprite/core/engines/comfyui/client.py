"""HTTP and WebSocket client for communicating with a local or remote ComfyUI instance."""

import time
from typing import Any, Dict, Optional
import urllib.parse

import requests

from py_action_sprite.domain.exceptions import ComfyUIError


class ComfyUIClient:
    """Client for dispatching workflows and managing assets on a ComfyUI server."""

    def __init__(self, server_address: str = "127.0.0.1:8188") -> None:
        """Initialize client with server address.

        Args:
            server_address: IP/host:port or full URL of ComfyUI (e.g. '127.0.0.1:8188').
        """
        self.server_address = server_address.strip()
        self.base_url = self._normalize_base_url(self.server_address)

    @staticmethod
    def _normalize_base_url(url: str) -> str:
        """Ensure standard scheme and trim trailing slash."""
        url = url.strip()
        if not url.startswith("http://") and not url.startswith("https://"):
            url = f"http://{url}"
        return url.rstrip("/")

    def check_health(self, timeout: float = 3.0) -> bool:
        """Check whether ComfyUI server is online and responding.

        Args:
            timeout: Maximum seconds to wait for response.

        Returns:
            True if server responds with HTTP 200, False otherwise.
        """
        try:
            resp = requests.get(f"{self.base_url}/system_stats", timeout=timeout)
            return resp.status_code == 200
        except Exception:
            return False

    def upload_image(
        self,
        image_bytes: bytes,
        filename: str,
        overwrite: bool = True,
        timeout: float = 30.0,
    ) -> str:
        """Upload an image to ComfyUI input directory.

        Args:
            image_bytes: Raw PNG or JPEG image byte content.
            filename: Target filename in ComfyUI input directory.
            overwrite: Whether to overwrite existing file on server.
            timeout: Request timeout in seconds.

        Returns:
            Server confirmed filename string.

        Raises:
            ComfyUIError: If upload request fails.
        """
        files = {"image": (filename, image_bytes, "image/png")}
        data = {"overwrite": "true" if overwrite else "false"}

        try:
            resp = requests.post(
                f"{self.base_url}/upload/image",
                files=files,
                data=data,
                timeout=timeout,
            )
            if resp.status_code != 200:
                raise ComfyUIError(
                    f"Failed to upload image '{filename}' to ComfyUI (HTTP {resp.status_code}): {resp.text}"
                )
            res_json = resp.json()
            return res_json.get("name", filename)
        except Exception as e:
            if isinstance(e, ComfyUIError):
                raise
            raise ComfyUIError(f"Error connecting to ComfyUI /upload/image: {e}") from e

    def queue_prompt(
        self,
        workflow: Dict[str, Any],
        client_id: Optional[str] = None,
        timeout: float = 30.0,
    ) -> str:
        """Submit a prompt workflow graph to ComfyUI execution queue.

        Args:
            workflow: Dictionary mapping node IDs to node configurations.
            client_id: Optional unique client identifier string.
            timeout: Request timeout in seconds.

        Returns:
            Unique prompt_id string.

        Raises:
            ComfyUIError: If prompt validation fails or server rejects workflow.
        """
        payload: Dict[str, Any] = {"prompt": workflow}
        if client_id is not None:
            payload["client_id"] = client_id

        try:
            resp = requests.post(f"{self.base_url}/prompt", json=payload, timeout=timeout)
            if resp.status_code != 200:
                raise ComfyUIError(
                    f"Failed to queue prompt in ComfyUI (HTTP {resp.status_code}): {resp.text}"
                )
            res_json = resp.json()
            if "error" in res_json:
                raise ComfyUIError(f"ComfyUI prompt error: {res_json['error']}")
            if "node_errors" in res_json and res_json["node_errors"]:
                raise ComfyUIError(f"ComfyUI node validation errors: {res_json['node_errors']}")
            if "prompt_id" not in res_json:
                raise ComfyUIError(f"ComfyUI did not return prompt_id: {res_json}")
            return str(res_json["prompt_id"])
        except Exception as e:
            if isinstance(e, ComfyUIError):
                raise
            raise ComfyUIError(f"Error submitting prompt to ComfyUI: {e}") from e

    def get_history(self, prompt_id: str, timeout: float = 10.0) -> Dict[str, Any]:
        """Fetch execution status and outputs for a specific prompt ID.

        Args:
            prompt_id: Unique prompt execution identifier.
            timeout: Request timeout in seconds.

        Returns:
            Dictionary mapping prompt IDs to execution histories.

        Raises:
            ComfyUIError: If history query fails.
        """
        try:
            resp = requests.get(f"{self.base_url}/history/{prompt_id}", timeout=timeout)
            if resp.status_code != 200:
                raise ComfyUIError(
                    f"Failed to get history for prompt '{prompt_id}' (HTTP {resp.status_code}): {resp.text}"
                )
            return resp.json()
        except Exception as e:
            if isinstance(e, ComfyUIError):
                raise
            raise ComfyUIError(f"Error querying ComfyUI history for prompt '{prompt_id}': {e}") from e

    def wait_for_execution(
        self,
        prompt_id: str,
        poll_interval: float = 0.5,
        timeout: float = 180.0,
    ) -> Dict[str, Any]:
        """Poll ComfyUI history until prompt execution is complete.

        Args:
            prompt_id: Prompt ID to monitor.
            poll_interval: Seconds between successive status checks.
            timeout: Maximum seconds to wait before timing out.

        Returns:
            Execution data dictionary containing outputs.

        Raises:
            ComfyUIError: If execution times out or finishes with errors.
        """
        start_time = time.time()
        while time.time() - start_time < timeout:
            history = self.get_history(prompt_id)
            if prompt_id in history:
                prompt_data = history[prompt_id]
                status = prompt_data.get("status", {})
                if status.get("status_str") == "error":
                    raise ComfyUIError(f"ComfyUI execution failed: {status.get('messages', 'Unknown error')}")
                if "outputs" in prompt_data and prompt_data["outputs"]:
                    return prompt_data
            time.sleep(poll_interval)

        raise ComfyUIError(f"ComfyUI execution timed out after {timeout:.1f} seconds for prompt '{prompt_id}'")

    def get_image(
        self,
        filename: str,
        subfolder: str = "",
        folder_type: str = "output",
        timeout: float = 60.0,
    ) -> bytes:
        """Download generated image bytes from ComfyUI /view endpoint.

        Args:
            filename: Image filename on ComfyUI server.
            subfolder: Subfolder name within ComfyUI output directory.
            folder_type: Storage type ('output', 'input', 'temp').
            timeout: Request timeout in seconds.

        Returns:
            Raw image file bytes.

        Raises:
            ComfyUIError: If image retrieval fails.
        """
        params = {"filename": filename, "subfolder": subfolder, "type": folder_type}
        try:
            resp = requests.get(f"{self.base_url}/view", params=params, timeout=timeout)
            if resp.status_code != 200:
                raise ComfyUIError(
                    f"Failed to download image '{filename}' from ComfyUI (HTTP {resp.status_code})"
                )
            return resp.content
        except Exception as e:
            if isinstance(e, ComfyUIError):
                raise
            raise ComfyUIError(f"Error fetching image '{filename}' from ComfyUI: {e}") from e

    def generate_and_fetch(
        self,
        workflow: Dict[str, Any],
        client_id: Optional[str] = None,
        timeout: float = 180.0,
    ) -> bytes:
        """Queue prompt, wait for execution, and return the primary output image bytes.

        Args:
            workflow: ComfyUI node graph dictionary.
            client_id: Optional client ID.
            timeout: Maximum timeout in seconds for queueing and generation.

        Returns:
            Raw generated image bytes.

        Raises:
            ComfyUIError: If submission, generation, or retrieval fails.
        """
        prompt_id = self.queue_prompt(workflow, client_id=client_id, timeout=min(timeout, 30.0))
        exec_data = self.wait_for_execution(prompt_id, timeout=timeout)

        # Locate output image
        outputs = exec_data.get("outputs", {})
        for node_id, node_output in outputs.items():
            if "images" in node_output and node_output["images"]:
                img_info = node_output["images"][0]
                filename = img_info["filename"]
                subfolder = img_info.get("subfolder", "")
                folder_type = img_info.get("type", "output")
                return self.get_image(filename=filename, subfolder=subfolder, folder_type=folder_type)

        raise ComfyUIError(f"No output images found in ComfyUI history for prompt '{prompt_id}'")

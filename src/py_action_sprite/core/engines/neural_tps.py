"""Neural Thin-Plate Spline Motion Model (TPSMM) ONNX Engine (Phase 4)."""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.models import (
    Frame,
    PoseTransform,
    RigModel,
    SquashStretchConfig,
)
from py_action_sprite.core.actions.base import BaseKinematicAction
from py_action_sprite.core.engines.base import IAnimationEngine
from py_action_sprite.core.motion.retargeter import MotionRetargeter


class ModelNotFoundError(FileNotFoundError):
    """Raised when required ONNX neural motion model files are missing."""
    pass


@dataclass
class TPSConfig:
    """Configuration options for Neural TPSMM ONNX inference."""

    model_dir: Path = field(
        default_factory=lambda: Path.home() / ".cache" / "py_action_sprite" / "models" / "tpsmm"
    )
    auto_download: bool = True
    target_size: Tuple[int, int] = (256, 256)
    providers: Optional[List[str]] = None
    kp_detector_filename: str = "kp_detector.onnx"
    generator_filename: str = "inpainting_generator.onnx"


class TPSModelManager:
    """Manages downloading, local storage, and path resolution for TPSMM ONNX models."""

    # Official community ONNX weights archive
    RELEASE_ZIP_URL = (
        "https://github.com/instant-high/Thin-plate-spline-motion-model-ONNX/releases/download/tpsmm-onnx/tpsmm_onnx_models_v2.zip"
    )

    def __init__(self, config: Optional[TPSConfig] = None) -> None:
        self.config = config if config is not None else TPSConfig()

    @property
    def kp_detector_path(self) -> Path:
        return self.config.model_dir / self.config.kp_detector_filename

    @property
    def generator_path(self) -> Path:
        primary = self.config.model_dir / self.config.generator_filename
        if primary.exists():
            return primary
        alt = self.config.model_dir / "tpsmm_rel.onnx"
        if alt.exists():
            return alt
        return primary

    def models_exist(self) -> bool:
        """Check whether both required ONNX model files exist locally."""
        return self.kp_detector_path.exists() and self.generator_path.exists()

    def ensure_models(self) -> Tuple[Path, Path]:
        """Ensure model weights exist, downloading and unpacking if auto_download is enabled."""
        if self.models_exist():
            return self.kp_detector_path, self.generator_path

        if not self.config.auto_download:
            raise ModelNotFoundError(
                f"Required TPSMM ONNX model files not found in '{self.config.model_dir}'. "
                f"Missing: '{self.config.kp_detector_filename}' or '{self.config.generator_filename}'. "
                f"You can download the models archive from:\n"
                f"{self.RELEASE_ZIP_URL}\n"
                f"and extract 'kp_detector.onnx' and 'tpsmm_rel.onnx' into '{self.config.model_dir}'."
            )

        self.config.model_dir.mkdir(parents=True, exist_ok=True)
        zip_dest = self.config.model_dir / "tpsmm_models.zip"

        import shutil
        import urllib.request
        import zipfile

        try:
            # Download with custom User-Agent header (required for GitHub Releases)
            req = urllib.request.Request(
                self.RELEASE_ZIP_URL,
                headers={"User-Agent": "PyActionSprite/0.1.0"},
            )
            with urllib.request.urlopen(req) as resp, open(zip_dest, "wb") as out_file:
                shutil.copyfileobj(resp, out_file)

            # Unpack ONNX models
            with zipfile.ZipFile(zip_dest, "r") as zf:
                zf.extractall(self.config.model_dir)

            # Ensure inpainting_generator.onnx alias exists if tpsmm_rel.onnx was unpacked
            rel_path = self.config.model_dir / "tpsmm_rel.onnx"
            gen_path = self.config.model_dir / self.config.generator_filename
            if rel_path.exists() and not gen_path.exists():
                shutil.copyfile(rel_path, gen_path)

            # Clean up temporary zip
            if zip_dest.exists():
                zip_dest.unlink()

        except Exception as e:
            if zip_dest.exists():
                zip_dest.unlink()
            raise ModelNotFoundError(
                f"Failed to auto-download TPSMM ONNX models from '{self.RELEASE_ZIP_URL}': {e}.\n"
                f"Please download the zip manually from:\n"
                f"{self.RELEASE_ZIP_URL}\n"
                f"and extract 'kp_detector.onnx' and 'tpsmm_rel.onnx' into '{self.config.model_dir}'."
            ) from e

        return self.kp_detector_path, self.generator_path


class NeuralWarpingEngine(IAnimationEngine):
    """Deep learning 2D motion flow and neural inpainting engine using ONNX Runtime.

    Leverages pre-trained Thin-Plate Spline Motion Models (TPSMM) to execute
    organic deformations, clothing/hair dynamics, and neural inpainting of occluded regions.
    """

    name = "neural_tps"

    def __init__(
        self,
        config: Optional[TPSConfig] = None,
        model_manager: Optional[TPSModelManager] = None,
        retargeter: Optional[MotionRetargeter] = None,
    ) -> None:
        self.config = config if config is not None else TPSConfig()
        self.model_manager = model_manager if model_manager is not None else TPSModelManager(self.config)
        self.retargeter = retargeter if retargeter is not None else MotionRetargeter()

        self._kp_session: Optional[Any] = None
        self._generator_session: Optional[Any] = None
        self._is_loaded: bool = False

    def _resolve_providers(self) -> List[str]:
        """Select optimal onnxruntime execution providers with CPU fallback."""
        if ort is None:
            return ["CPUExecutionProvider"]

        available = ort.get_available_providers()
        desired = self.config.providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return [p for p in desired if p in available] or ["CPUExecutionProvider"]

    def _ensure_loaded(self) -> None:
        """Initialize ONNX inference sessions if not already loaded."""
        if self._is_loaded:
            return

        if ort is None:
            raise RuntimeError("onnxruntime is required for NeuralWarpingEngine.")

        kp_path, gen_path = self.model_manager.ensure_models()
        providers = self._resolve_providers()

        self._kp_session = ort.InferenceSession(str(kp_path), providers=providers)
        self._generator_session = ort.InferenceSession(str(gen_path), providers=providers)
        self._is_loaded = True

    def _normalize_image(
        self, image: Union[np.ndarray, Image.Image, Path, str]
    ) -> np.ndarray:
        """Convert input to uint8 RGBA numpy array."""
        if isinstance(image, (str, Path)):
            p = Path(image)
            if not p.exists():
                raise FileNotFoundError(f"Image file does not exist: {p}")
            pil_img = Image.open(p).convert("RGBA")
            return np.array(pil_img, dtype=np.uint8)
        elif isinstance(image, Image.Image):
            pil_img = image if image.mode == "RGBA" else image.convert("RGBA")
            return np.array(pil_img, dtype=np.uint8)
        elif isinstance(image, np.ndarray):
            if image.ndim == 3 and image.shape[2] == 4:
                return image.astype(np.uint8)
            elif image.ndim == 3 and image.shape[2] == 3:
                alpha = np.full((image.shape[0], image.shape[1], 1), 255, dtype=np.uint8)
                return np.concatenate([image, alpha], axis=2)
            else:
                raise ValueError(f"Unsupported image shape: {image.shape}")
        else:
            raise TypeError(f"Unsupported image input type: {type(image)}")

    def preprocess_image(
        self,
        image: np.ndarray,
        target_size: Tuple[int, int] = (256, 256),
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Pad and normalize image to (1, 3, target_h, target_w) float32 in [0, 1].

        Returns:
            Tuple of:
                tensor: (1, 3, target_h, target_w) float32 array.
                pad_info: Dict with original shape and padding offsets for unpadding.
        """
        orig_h, orig_w = image.shape[:2]
        target_w, target_h = target_size

        # Aspect-ratio preserving letterbox scale
        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))

        # Extract RGB on black background
        rgb = image[:, :, :3]
        alpha = image[:, :, 3].astype(np.float32) / 255.0
        clean_rgb = (rgb.astype(np.float32) * alpha[:, :, np.newaxis]).astype(np.uint8)

        resized = cv2.resize(clean_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Pad to target_size
        pad_top = (target_h - new_h) // 2
        pad_bottom = target_h - new_h - pad_top
        pad_left = (target_w - new_w) // 2
        pad_right = target_w - new_w - pad_left

        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )

        # Normalize to [0, 1] and permute to NCHW
        tensor = (padded.astype(np.float32) / 255.0).transpose((2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0)

        pad_info = {
            "orig_shape": (orig_h, orig_w),
            "scale": scale,
            "pad": (pad_top, pad_bottom, pad_left, pad_right),
            "new_size": (new_w, new_h),
        }
        return tensor, pad_info

    def unpad_image(
        self,
        tensor_rgb: np.ndarray,
        pad_info: Dict[str, Any],
    ) -> np.ndarray:
        """Unpad a (1, 3, target_h, target_w) or (target_h, target_w, 3) tensor back to original size."""
        if tensor_rgb.ndim == 4:
            # (1, 3, H, W) -> (H, W, 3)
            img = tensor_rgb[0].transpose((1, 2, 0))
        else:
            img = tensor_rgb

        img_uint8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)

        pad_top, pad_bottom, pad_left, pad_right = pad_info["pad"]
        new_w, new_h = pad_info["new_size"]
        orig_h, orig_w = pad_info["orig_shape"]

        cropped = img_uint8[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
        restored = cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        return restored

    def deform_mesh(
        self,
        rig: RigModel,
        pose: PoseTransform,
    ) -> np.ndarray:
        """Deform mesh vertices (satisfies IAnimationEngine protocol)."""
        if not rig.has_mesh or rig.vertices is None:
            return np.zeros((0, 2), dtype=np.float32)
        dx, dy = pose.root_offset
        return rig.vertices + np.array([dx, dy], dtype=np.float32)

    @staticmethod
    def _extract_input_names(session: Any) -> List[str]:
        """Safely extract string input names from an ONNX session or mock."""
        if hasattr(session, "get_inputs"):
            try:
                inputs = session.get_inputs()
                names: List[str] = []
                for inp in inputs:
                    if hasattr(inp, "name") and isinstance(inp.name, str):
                        names.append(inp.name)
                return names
            except Exception:
                return []
        return []

    def render_frame(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        rig: RigModel,
        pose: PoseTransform,
        canvas_size: Optional[Tuple[int, int]] = None,
        frame_index: int = 0,
        duration_ms: float = 83.33,
    ) -> Frame:
        """Render a single character frame using TPSMM ONNX inference."""
        rgba = self._normalize_image(image)
        self._ensure_loaded()

        src_tensor, pad_info = self.preprocess_image(rgba, target_size=self.config.target_size)

        # 1. Keypoint Detector on source
        kp_input_names = self._extract_input_names(self._kp_session)
        if kp_input_names:
            kp_feed = {kp_input_names[0]: src_tensor}
        else:
            kp_feed = {"source": src_tensor, "source_image": src_tensor}

        kp_outputs = self._kp_session.run(None, kp_feed)
        kp_src_val = kp_outputs[0]  # Shape: (1, K, 2)
        kp_src_jac = kp_outputs[1] if len(kp_outputs) > 1 else None

        # 2. Driving keypoint displacement from pose rotations & root offset
        dx, dy = pose.root_offset
        scale_x = (2.0 * dx) / float(max(1, rgba.shape[1]))
        scale_y = (2.0 * dy) / float(max(1, rgba.shape[0]))

        kp_drv_val = np.copy(kp_src_val)
        kp_drv_val[:, :, 0] = np.clip(kp_drv_val[:, :, 0] + scale_x, -1.0, 1.0)
        kp_drv_val[:, :, 1] = np.clip(kp_drv_val[:, :, 1] + scale_y, -1.0, 1.0)

        # Apply limb angle displacement to keypoints
        half_k = max(1, kp_drv_val.shape[1] // 2)
        l_hip_rot = math.radians(pose.joint_rotations.get("left_hip", 0.0))
        r_hip_rot = math.radians(pose.joint_rotations.get("right_hip", 0.0))
        kp_drv_val[:, :half_k, 0] = np.clip(
            kp_drv_val[:, :half_k, 0] + float(0.05 * math.sin(l_hip_rot)), -1.0, 1.0
        )
        kp_drv_val[:, half_k:, 0] = np.clip(
            kp_drv_val[:, half_k:, 0] + float(0.05 * math.sin(r_hip_rot)), -1.0, 1.0
        )

        kp_drv_jac = np.copy(kp_src_jac) if kp_src_jac is not None else None

        # 3. Dense motion & inpainting generator
        tensor_lookup: Dict[str, Any] = {
            "source": src_tensor,
            "kp_source": kp_src_val,
            "driving": src_tensor,
            "kp_driving": kp_drv_val,
            "source_image": src_tensor,
            "driving_image": src_tensor,
            "kp_source_value": kp_src_val,
            "kp_driving_value": kp_drv_val,
        }
        if kp_src_jac is not None:
            tensor_lookup["kp_source_jacobian"] = kp_src_jac
        if kp_drv_jac is not None:
            tensor_lookup["kp_driving_jacobian"] = kp_drv_jac

        gen_input_names = self._extract_input_names(self._generator_session)
        if gen_input_names:
            gen_feed: Dict[str, Any] = {}
            for name in gen_input_names:
                if name in tensor_lookup:
                    gen_feed[name] = tensor_lookup[name]
                elif "kp" in name.lower():
                    gen_feed[name] = kp_drv_val if "driv" in name.lower() else kp_src_val
                else:
                    gen_feed[name] = src_tensor
        else:
            gen_feed = {
                "source": src_tensor,
                "source_image": src_tensor,
                "kp_source": kp_src_val,
                "kp_source_value": kp_src_val,
                "kp_driving": kp_drv_val,
                "kp_driving_value": kp_drv_val,
            }

        gen_outputs = self._generator_session.run(None, gen_feed)
        warped_rgb_tensor = gen_outputs[0]

        # 4. Unpad to original size
        restored_rgb = self.unpad_image(warped_rgb_tensor, pad_info)

        # 5. Extract alpha and composite
        orig_alpha = rgba[:, :, 3]
        if np.all(orig_alpha == 255):
            out_rgba = np.dstack([restored_rgb, orig_alpha])
        else:
            M_shift = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted_mask = cv2.warpAffine(
                orig_alpha,
                M_shift,
                (rgba.shape[1], rgba.shape[0]),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            kernel_size = max(5, int(min(rgba.shape[:2]) * 0.05) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            dilated_silhouette = cv2.dilate(shifted_mask, kernel)

            gray = cv2.cvtColor(restored_rgb, cv2.COLOR_RGB2GRAY)
            bright_alpha = np.where(
                gray > 15, 255, (gray.astype(np.float32) / 15.0 * 255.0)
            ).astype(np.uint8)
            dark_character = np.where(
                (dilated_silhouette > 50) & (gray <= 15), 255, 0
            ).astype(np.uint8)
            alpha = np.maximum(bright_alpha, dark_character)
            alpha = np.where(dilated_silhouette > 0, alpha, 0).astype(np.uint8)
            alpha = cv2.medianBlur(alpha, 3)

            out_rgba = np.dstack([restored_rgb, alpha])

        if canvas_size is not None and (
            canvas_size[0] != rgba.shape[1] or canvas_size[1] != rgba.shape[0]
        ):
            out_rgba = cv2.resize(out_rgba, canvas_size, interpolation=cv2.INTER_LINEAR)

        return Frame(
            index=frame_index,
            image=out_rgba,
            duration_ms=duration_ms,
        )

    def render_animation(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        action: Union[ActionType, str, BaseKinematicAction],
        number_of_frames: int = 8,
        rig: Optional[RigModel] = None,
        canvas_size: Optional[Tuple[int, int]] = None,
        fps: int = 12,
        squash_stretch: bool = True,
        squash_config: Optional[SquashStretchConfig] = None,
    ) -> List[Frame]:
        """Generate a complete multi-frame animation sequence using Neural TPSMM."""
        if number_of_frames < 2:
            raise ValueError(f"number_of_frames must be >= 2, got {number_of_frames}")

        action_name = str(action.value if isinstance(action, ActionType) else action).lower()
        if hasattr(action, "name"):
            action_name = str(action.name).lower()

        trajectory = self.retargeter.get_action_trajectory(
            action_name=action_name,
            number_of_frames=number_of_frames,
        )

        duration_ms = 1000.0 / float(max(1, fps))
        frames: List[Frame] = []

        for i, pose in enumerate(trajectory):
            frame = self.render_frame(
                image=image,
                rig=rig if rig is not None else RigModel(keypoints={}),
                pose=pose,
                canvas_size=canvas_size,
                frame_index=i,
                duration_ms=duration_ms,
            )
            frames.append(frame)

        return frames

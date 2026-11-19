"""Anatomical Layer Segmentation and Joint Socket Dilation for 2.5D character rigging."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from py_action_sprite.domain.models import Keypoint, RigModel
from py_action_sprite.core.rigging.joint_detector import JointEstimator


@dataclass
class CharacterLayer:
    """Isolated anatomical 2D body layer with localized mask, texture, and joint pivot."""

    name: str
    mask: np.ndarray  # Shape: (H, W), dtype: uint8, values: 0 or 255
    texture: np.ndarray  # Shape: (H, W, 4), dtype: uint8 RGBA
    pivot: Tuple[float, float]  # (x, y) joint pivot around which this layer rotates
    parent_joint: str  # Name of the controlling anatomical keypoint
    default_z_index: int = 2  # Default depth rendering order

    @property
    def width(self) -> int:
        """Layer canvas width."""
        return int(self.mask.shape[1])

    @property
    def height(self) -> int:
        """Layer canvas height."""
        return int(self.mask.shape[0])

    @property
    def is_empty(self) -> bool:
        """Whether the layer contains zero non-transparent pixels."""
        return bool(np.count_nonzero(self.mask) == 0)

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Compute (x, y, w, h) bounding box of this layer."""
        if self.is_empty:
            return (0, 0, 0, 0)
        return tuple(cv2.boundingRect(self.mask))


class JointSocketDilator:
    """Expands layer masks and synthesized textures around joint pivots to prevent rotation seams."""

    def __init__(self, default_radius: int = 8) -> None:
        self.default_radius = default_radius

    def dilate_socket(
        self,
        mask_parent: np.ndarray,
        mask_child: np.ndarray,
        pivot: Tuple[float, float],
        silhouette_mask: np.ndarray,
        radius: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Expand adjacent layer masks around a joint pivot.

        Args:
            mask_parent: Parent layer binary mask (H, W).
            mask_child: Child layer binary mask (H, W).
            pivot: (x, y) joint pivot coordinate.
            silhouette_mask: Binary mask of the overall character (H, W).
            radius: Radius in pixels for socket expansion.

        Returns:
            Tuple of dilated (mask_parent, mask_child).
        """
        r = radius if radius is not None else self.default_radius
        h, w = silhouette_mask.shape[:2]
        px, py = pivot

        # Create circular disk centered at pivot
        y_grid, x_grid = np.ogrid[:h, :w]
        dist_sq = (x_grid - px) ** 2 + (y_grid - py) ** 2
        disk_mask = (dist_sq <= r * r) & (silhouette_mask > 0)

        # Both parent and child absorb the intersection region
        new_parent_mask = np.copy(mask_parent)
        new_child_mask = np.copy(mask_child)

        new_parent_mask[disk_mask] = 255
        new_child_mask[disk_mask] = 255

        return new_parent_mask, new_child_mask


class LayerSegmenter:
    """Segments a 2D character silhouette into distinct, depth-ordered anatomical layers."""

    # Default Z-index mapping (Meta Animated Drawings standard)
    DEFAULT_Z_INDICES: Dict[str, int] = {
        "right_arm_lower": 0,
        "right_arm_upper": 0,
        "right_leg_lower": 1,
        "right_leg_upper": 1,
        "torso": 2,
        "left_leg_upper": 3,
        "left_leg_lower": 3,
        "head": 4,
        "left_arm_upper": 5,
        "left_arm_lower": 5,
    }

    def __init__(
        self,
        dilator: Optional[JointSocketDilator] = None,
        socket_dilation_radius: Optional[int] = None,
    ) -> None:
        self.dilator = dilator if dilator is not None else JointSocketDilator(
            default_radius=socket_dilation_radius or 8
        )
        self.estimator = JointEstimator()

    def _load_rgba(
        self, image: Union[np.ndarray, Image.Image, Path, str]
    ) -> np.ndarray:
        """Normalize input to uint8 RGBA numpy array."""
        if isinstance(image, (str, Path)):
            img_path = Path(image)
            if not img_path.exists():
                raise FileNotFoundError(f"Character image file does not exist: {img_path}")
            pil_img = Image.open(img_path).convert("RGBA")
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
            raise TypeError(f"Unsupported image type: {type(image)}")

    def _dist_to_segment(
        self,
        px: np.ndarray,
        py: np.ndarray,
        ax: float,
        ay: float,
        bx: float,
        by: float,
    ) -> np.ndarray:
        """Compute Euclidean distance from pixel arrays (px, py) to segment AB."""
        abx = bx - ax
        aby = by - ay
        ab_len_sq = abx * abx + aby * aby
        if ab_len_sq < 1e-6:
            return np.hypot(px - ax, py - ay)

        t = ((px - ax) * abx + (py - ay) * aby) / ab_len_sq
        t = np.clip(t, 0.0, 1.0)
        nearest_x = ax + t * abx
        nearest_y = ay + t * aby
        return np.hypot(px - nearest_x, py - nearest_y)

    def segment_character(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        keypoints: Optional[Dict[str, Keypoint]] = None,
        rig: Optional[RigModel] = None,
    ) -> Dict[str, CharacterLayer]:
        """Segment a character image into anatomical layers with dilated joint sockets.

        Args:
            image: RGBA character image (Path, PIL, or numpy array).
            keypoints: Optional dictionary of anatomical keypoints.
            rig: Optional RigModel containing keypoints.

        Returns:
            Dict mapping layer names to CharacterLayer objects.
        """
        rgba = self._load_rgba(image)
        h, w = rgba.shape[:2]
        silhouette = (rgba[:, :, 3] > 10).astype(np.uint8) * 255

        # Resolve keypoints
        kp_dict: Dict[str, Keypoint]
        if keypoints is not None:
            kp_dict = keypoints
        elif rig is not None and rig.keypoints:
            kp_dict = rig.keypoints
        else:
            kp_dict = self.estimator.estimate_joints(rgba)

        # Ensure all standard anatomical keypoints exist (fallback to safe geometric defaults)
        cx, cy = w / 2.0, h / 2.0
        head_kp = kp_dict.get("head", Keypoint(name="head", x=cx, y=cy * 0.2))
        neck_kp = kp_dict.get("neck", Keypoint(name="neck", x=cx, y=cy * 0.4))
        torso_kp = kp_dict.get("torso", Keypoint(name="torso", x=cx, y=cy * 0.8))
        root_kp = kp_dict.get("root", kp_dict.get("pelvis", Keypoint(name="root", x=cx, y=cy * 1.1)))

        l_sh = kp_dict.get("left_shoulder", Keypoint(name="left_shoulder", x=cx - 30.0, y=cy * 0.6))
        l_el = kp_dict.get("left_elbow", Keypoint(name="left_elbow", x=cx - 45.0, y=cy * 0.9))
        l_hd = kp_dict.get("left_hand", Keypoint(name="left_hand", x=cx - 50.0, y=cy * 1.2))

        r_sh = kp_dict.get("right_shoulder", Keypoint(name="right_shoulder", x=cx + 30.0, y=cy * 0.6))
        r_el = kp_dict.get("right_elbow", Keypoint(name="right_elbow", x=cx + 45.0, y=cy * 0.9))
        r_hd = kp_dict.get("right_hand", Keypoint(name="right_hand", x=cx + 50.0, y=cy * 1.2))

        l_hip = kp_dict.get("left_hip", Keypoint(name="left_hip", x=cx - 20.0, y=cy * 1.1))
        l_knee = kp_dict.get("left_knee", Keypoint(name="left_knee", x=cx - 20.0, y=cy * 1.5))
        l_foot = kp_dict.get("left_foot", Keypoint(name="left_foot", x=cx - 20.0, y=cy * 1.9))

        r_hip = kp_dict.get("right_hip", Keypoint(name="right_hip", x=cx + 20.0, y=cy * 1.1))
        r_knee = kp_dict.get("right_knee", Keypoint(name="right_knee", x=cx + 20.0, y=cy * 1.5))
        r_foot = kp_dict.get("right_foot", Keypoint(name="right_foot", x=cx + 20.0, y=cy * 1.9))

        # Define segments: (layer_name, (ax, ay), (bx, by), parent_joint, pivot, weight_bias)
        # Using segment endpoints and slight bias for anatomical naturalness
        segments_def = [
            ("head", (head_kp.x, head_kp.y - 15.0), (neck_kp.x, neck_kp.y), "neck", (neck_kp.x, neck_kp.y), 1.0),
            ("torso", (neck_kp.x, neck_kp.y), (root_kp.x, root_kp.y), "root", (root_kp.x, root_kp.y), 1.0),
            ("left_arm_upper", (l_sh.x, l_sh.y), (l_el.x, l_el.y), "left_shoulder", (l_sh.x, l_sh.y), 1.0),
            ("left_arm_lower", (l_el.x, l_el.y), (l_hd.x, l_hd.y), "left_elbow", (l_el.x, l_el.y), 1.0),
            ("right_arm_upper", (r_sh.x, r_sh.y), (r_el.x, r_el.y), "right_shoulder", (r_sh.x, r_sh.y), 1.0),
            ("right_arm_lower", (r_el.x, r_el.y), (r_hd.x, r_hd.y), "right_elbow", (r_el.x, r_el.y), 1.0),
            ("left_leg_upper", (l_hip.x, l_hip.y), (l_knee.x, l_knee.y), "left_hip", (l_hip.x, l_hip.y), 1.0),
            ("left_leg_lower", (l_knee.x, l_knee.y), (l_foot.x, l_foot.y), "left_knee", (l_knee.x, l_knee.y), 1.0),
            ("right_leg_upper", (r_hip.x, r_hip.y), (r_knee.x, r_knee.y), "right_hip", (r_hip.x, r_hip.y), 1.0),
            ("right_leg_lower", (r_knee.x, r_knee.y), (r_foot.x, r_foot.y), "right_knee", (r_knee.x, r_knee.y), 1.0),
        ]

        # Extract non-zero silhouette coordinates
        sil_y, sil_x = np.nonzero(silhouette > 0)
        num_pixels = len(sil_x)

        layer_masks: Dict[str, np.ndarray] = {
            name: np.zeros((h, w), dtype=np.uint8) for name, _, _, _, _, _ in segments_def
        }

        if num_pixels > 0:
            px = sil_x.astype(np.float32)
            py = sil_y.astype(np.float32)

            num_segments = len(segments_def)
            dist_matrix = np.zeros((num_segments, num_pixels), dtype=np.float32)

            for i, (name, (ax, ay), (bx, by), _, _, bias) in enumerate(segments_def):
                dists = self._dist_to_segment(px, py, ax, ay, bx, by) * bias
                # Special head rule: pixels above neck are strongly biased to head
                if name == "head":
                    dists = np.where(py < neck_kp.y, dists * 0.7, dists * 1.5)
                elif name == "torso":
                    dists = np.where(py < neck_kp.y, dists * 2.0, dists)
                dist_matrix[i, :] = dists

            # Assign each pixel to the nearest segment
            best_segment_idx = np.argmin(dist_matrix, axis=0)

            for i, (name, _, _, _, _, _) in enumerate(segments_def):
                matched = best_segment_idx == i
                if np.any(matched):
                    layer_masks[name][sil_y[matched], sil_x[matched]] = 255

        # -------------------------------------------------------------
        # Apply Joint Socket Dilation to guarantee seamless overlaps
        # -------------------------------------------------------------
        char_height = float(max(10, np.max(sil_y) - np.min(sil_y))) if num_pixels > 0 else float(h)
        dynamic_radius = max(self.dilator.default_radius, int(0.045 * char_height))

        # Joint socket connections: (parent_layer, child_layer, pivot)
        connections = [
            ("torso", "head", (neck_kp.x, neck_kp.y)),
            ("torso", "left_arm_upper", (l_sh.x, l_sh.y)),
            ("left_arm_upper", "left_arm_lower", (l_el.x, l_el.y)),
            ("torso", "right_arm_upper", (r_sh.x, r_sh.y)),
            ("right_arm_upper", "right_arm_lower", (r_el.x, r_el.y)),
            ("torso", "left_leg_upper", (l_hip.x, l_hip.y)),
            ("left_leg_upper", "left_leg_lower", (l_knee.x, l_knee.y)),
            ("torso", "right_leg_upper", (r_hip.x, r_hip.y)),
            ("right_leg_upper", "right_leg_lower", (r_knee.x, r_knee.y)),
        ]

        for p_name, c_name, pivot in connections:
            if p_name in layer_masks and c_name in layer_masks:
                p_mask, c_mask = self.dilator.dilate_socket(
                    mask_parent=layer_masks[p_name],
                    mask_child=layer_masks[c_name],
                    pivot=pivot,
                    silhouette_mask=silhouette,
                    radius=dynamic_radius,
                )
                layer_masks[p_name] = p_mask
                layer_masks[c_name] = c_mask

        # Construct CharacterLayer objects
        layers: Dict[str, CharacterLayer] = {}
        for name, _, _, parent_joint, pivot, _ in segments_def:
            mask = layer_masks[name]
            # Construct RGBA texture from source image
            tex = np.zeros_like(rgba)
            mask_indices = mask > 0
            tex[mask_indices] = rgba[mask_indices]

            # In dilated regions where mask > 0, ensure alpha matches mask
            tex[mask_indices, 3] = np.maximum(tex[mask_indices, 3], mask[mask_indices])

            z_idx = self.DEFAULT_Z_INDICES.get(name, 2)
            layers[name] = CharacterLayer(
                name=name,
                mask=mask,
                texture=tex,
                pivot=pivot,
                parent_joint=parent_joint,
                default_z_index=z_idx,
            )

        return layers

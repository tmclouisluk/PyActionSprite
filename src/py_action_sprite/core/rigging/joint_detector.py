"""Anatomical joint estimation and skeletal hierarchy construction."""

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from py_action_sprite.domain.enums import JointType
from py_action_sprite.domain.exceptions import RiggingError
from py_action_sprite.domain.models import Bone, Keypoint
from py_action_sprite.core.rigging.mesh_generator import ContourExtractor


class JointEstimator:
    """Estimates anatomical keypoints and constructs skeletal bone hierarchies from 2D silhouettes."""

    def __init__(self, fallback_to_heuristic: bool = True) -> None:
        self.fallback_to_heuristic = fallback_to_heuristic
        self._contour_extractor = ContourExtractor()

    def _extract_mask_and_bbox(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        contour: Optional[np.ndarray] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Extract character binary mask and bounding box."""
        if isinstance(image, (str, Path)):
            img_path = Path(image)
            if not img_path.exists():
                raise RiggingError(f"Image file does not exist: {img_path}")
            pil_img = Image.open(img_path).convert("RGBA")
            rgba = np.array(pil_img, dtype=np.uint8)
            mask = (rgba[:, :, 3] > 10).astype(np.uint8) * 255
        elif isinstance(image, Image.Image):
            pil_img = image if image.mode == "RGBA" else image.convert("RGBA")
            rgba = np.array(pil_img, dtype=np.uint8)
            mask = (rgba[:, :, 3] > 10).astype(np.uint8) * 255
        elif isinstance(image, np.ndarray):
            if image.ndim == 2:
                mask = (image > 10).astype(np.uint8) * 255
            elif image.ndim == 3 and image.shape[2] == 4:
                mask = (image[:, :, 3] > 10).astype(np.uint8) * 255
            else:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                mask = (gray > 10).astype(np.uint8) * 255
        else:
            raise RiggingError(f"Unsupported image type: {type(image)}")

        if np.count_nonzero(mask) == 0:
            raise RiggingError("Cannot estimate joints from empty silhouette")

        if bbox is None:
            if contour is None:
                _, bbox = self._contour_extractor.extract(mask)
            else:
                bbox = tuple(cv2.boundingRect(contour.astype(np.int32)))

        return mask, bbox

    def _get_slice_center_x(
        self, mask: np.ndarray, y_start: int, y_end: int, default_x: float
    ) -> float:
        """Find the center-of-mass X coordinate in a horizontal slice."""
        h, w = mask.shape[:2]
        y0 = max(0, min(y_start, h - 1))
        y1 = max(y0 + 1, min(y_end, h))
        slice_mask = mask[y0:y1, :]

        pts = np.argwhere(slice_mask > 0)
        if len(pts) == 0:
            return default_x
        # pts has (row, col)
        return float(np.mean(pts[:, 1]))

    def estimate_joints(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        contour: Optional[np.ndarray] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[str, Keypoint]:
        """Estimate 10+ standard anatomical keypoints from the character silhouette.

        Returns:
            Dict mapping joint names to Keypoint objects.
        """
        mask, bbox = self._extract_mask_and_bbox(image, contour=contour, bbox=bbox)
        bx, by, bw, bh = bbox

        if bw <= 0 or bh <= 0:
            raise RiggingError(f"Invalid character bounding box: {bbox}")

        # Vertical proportions based on anatomical standards
        # Top = by, Bottom = by + bh
        # Head: ~12% from top
        # Neck: ~22% from top
        # Chest/Torso: ~38% from top
        # Pelvis/Root: ~55% from top
        # Knee: ~75% from top
        # Foot: ~95% from top
        cx = bx + bw / 2.0

        y_head = by + 0.12 * bh
        y_neck = by + 0.22 * bh
        y_torso = by + 0.38 * bh
        y_pelvis = by + 0.55 * bh
        y_knee = by + 0.75 * bh
        y_foot = by + 0.95 * bh

        # Ensure strict vertical monotonic ordering
        if not (y_head < y_neck < y_torso < y_pelvis < y_knee < y_foot):
            # Scale proportions if height is extremely small
            y_head = by + 0.10 * bh
            y_neck = by + 0.25 * bh
            y_torso = by + 0.40 * bh
            y_pelvis = by + 0.55 * bh
            y_knee = by + 0.75 * bh
            y_foot = by + 0.95 * bh

        # Centers of mass at each section
        x_head = self._get_slice_center_x(mask, int(by), int(by + 0.20 * bh), cx)
        x_neck = self._get_slice_center_x(mask, int(by + 0.18 * bh), int(by + 0.26 * bh), x_head)
        x_torso = self._get_slice_center_x(mask, int(by + 0.32 * bh), int(by + 0.44 * bh), x_neck)
        x_pelvis = self._get_slice_center_x(mask, int(by + 0.50 * bh), int(by + 0.60 * bh), x_torso)

        # Shoulders & Arms: height around 28% from top
        y_shoulder = by + 0.28 * bh
        shoulder_half_span = max(10.0, bw * 0.22)
        x_l_sh = max(float(bx + 5), x_torso - shoulder_half_span)
        x_r_sh = min(float(bx + bw - 5), x_torso + shoulder_half_span)
        if x_l_sh >= x_r_sh:
            x_l_sh = cx - 15.0
            x_r_sh = cx + 15.0

        # Elbows & Hands
        y_elbow = by + 0.42 * bh
        x_l_el = max(float(bx + 2), x_l_sh - bw * 0.08)
        x_r_el = min(float(bx + bw - 2), x_r_sh + bw * 0.08)

        y_hand = by + 0.55 * bh
        x_l_hd = max(float(bx + 1), x_l_el - bw * 0.05)
        x_r_hd = min(float(bx + bw - 1), x_r_el + bw * 0.05)

        # Hips: height around 58% from top
        y_hip = by + 0.58 * bh
        hip_half_span = max(8.0, bw * 0.16)
        x_l_hip = max(float(bx + 5), x_pelvis - hip_half_span)
        x_r_hip = min(float(bx + bw - 5), x_pelvis + hip_half_span)
        if x_l_hip >= x_r_hip:
            x_l_hip = cx - 10.0
            x_r_hip = cx + 10.0

        # Knees & Feet
        # Inspect lower mask for left/right leg clusters if present
        leg_slice = mask[int(by + 0.70 * bh) : int(by + 0.85 * bh), :]
        leg_pts = np.argwhere(leg_slice > 0)
        if len(leg_pts) > 0:
            left_side_pts = leg_pts[leg_pts[:, 1] < x_pelvis]
            right_side_pts = leg_pts[leg_pts[:, 1] >= x_pelvis]
            x_l_knee = float(np.mean(left_side_pts[:, 1])) if len(left_side_pts) > 0 else x_l_hip
            x_r_knee = float(np.mean(right_side_pts[:, 1])) if len(right_side_pts) > 0 else x_r_hip
        else:
            x_l_knee = x_l_hip
            x_r_knee = x_r_hip

        # Guarantee left < right
        if x_l_knee >= x_r_knee:
            x_l_knee = x_l_hip
            x_r_knee = x_r_hip

        x_l_foot = x_l_knee
        x_r_foot = x_r_knee

        # Clamp all keypoints within bounding box margin
        def clamp_pt(x: float, y: float) -> Tuple[float, float]:
            cx_clamped = max(float(bx), min(float(bx + bw), x))
            cy_clamped = max(float(by), min(float(by + bh), y))
            return cx_clamped, cy_clamped

        kp_dict = {
            "head": Keypoint(name="head", x=x_head, y=y_head, confidence=0.9),
            "neck": Keypoint(name="neck", x=x_neck, y=y_neck, confidence=0.9),
            "torso": Keypoint(name="torso", x=x_torso, y=y_torso, confidence=0.95),
            "chest": Keypoint(name="chest", x=x_torso, y=y_torso, confidence=0.95),
            "root": Keypoint(name="root", x=x_pelvis, y=y_pelvis, confidence=0.95),
            "pelvis": Keypoint(name="pelvis", x=x_pelvis, y=y_pelvis, confidence=0.95),
            "left_shoulder": Keypoint(name="left_shoulder", x=x_l_sh, y=y_shoulder, confidence=0.85),
            "left_elbow": Keypoint(name="left_elbow", x=x_l_el, y=y_elbow, confidence=0.8),
            "left_hand": Keypoint(name="left_hand", x=x_l_hd, y=y_hand, confidence=0.8),
            "right_shoulder": Keypoint(name="right_shoulder", x=x_r_sh, y=y_shoulder, confidence=0.85),
            "right_elbow": Keypoint(name="right_elbow", x=x_r_el, y=y_elbow, confidence=0.8),
            "right_hand": Keypoint(name="right_hand", x=x_r_hd, y=y_hand, confidence=0.8),
            "left_hip": Keypoint(name="left_hip", x=x_l_hip, y=y_hip, confidence=0.85),
            "left_knee": Keypoint(name="left_knee", x=x_l_knee, y=y_knee, confidence=0.85),
            "left_foot": Keypoint(name="left_foot", x=x_l_foot, y=y_foot, confidence=0.85),
            "right_hip": Keypoint(name="right_hip", x=x_r_hip, y=y_hip, confidence=0.85),
            "right_knee": Keypoint(name="right_knee", x=x_r_knee, y=y_knee, confidence=0.85),
            "right_foot": Keypoint(name="right_foot", x=x_r_foot, y=y_foot, confidence=0.85),
        }

        return kp_dict

    def build_bones(self, keypoints: Dict[str, Keypoint]) -> List[Bone]:
        """Construct the bone hierarchy from estimated keypoints.

        Returns:
            List of Bone objects representing the skeletal hierarchy.
        """
        bone_definitions = [
            ("spine", "root", "torso"),
            ("neck", "torso", "neck"),
            ("head", "neck", "head"),
            ("left_clavicle", "torso", "left_shoulder"),
            ("left_upper_arm", "left_shoulder", "left_elbow"),
            ("left_forearm", "left_elbow", "left_hand"),
            ("right_clavicle", "torso", "right_shoulder"),
            ("right_upper_arm", "right_shoulder", "right_elbow"),
            ("right_forearm", "right_elbow", "right_hand"),
            ("pelvis_to_left_hip", "root", "left_hip"),
            ("left_thigh", "left_hip", "left_knee"),
            ("left_shin", "left_knee", "left_foot"),
            ("pelvis_to_right_hip", "root", "right_hip"),
            ("right_thigh", "right_hip", "right_knee"),
            ("right_shin", "right_knee", "right_foot"),
        ]

        bones = []
        for name, parent_name, child_name in bone_definitions:
            if parent_name not in keypoints or child_name not in keypoints:
                continue
            parent = keypoints[parent_name]
            child = keypoints[child_name]
            length = parent.distance_to(child)
            rotation = math.atan2(child.y - parent.y, child.x - parent.x)
            bones.append(
                Bone(
                    name=name,
                    parent_joint=parent_name,
                    child_joint=child_name,
                    length=length,
                    rotation=rotation,
                )
            )

        if not bones:
            raise RiggingError("Failed to construct bones: no matching keypoints found")

        return bones


# Class alias for backward and naming compatibility
JointDetector = JointEstimator

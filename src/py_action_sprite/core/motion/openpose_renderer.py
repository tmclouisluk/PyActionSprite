"""OpenPose skeleton visualizer and strip renderer for ControlNet OpenPose conditioning.

Renders character skeletal poses into standard 18-keypoint OpenPose color-coded stick figures
on a black background, formatted for SD 1.5 + ControlNet OpenPose pipelines.
"""

import io
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from py_action_sprite.core.actions.base import BaseKinematicAction
from py_action_sprite.core.actions.registry import ActionRegistry
from py_action_sprite.core.engines.procedural import ForwardKinematics
from py_action_sprite.domain.enums import ActionType, JointType
from py_action_sprite.domain.models import Keypoint, PoseTransform, RigModel


class OpenPoseRenderer:
    """Renderer converting character skeletal coordinates into standard OpenPose conditioning images."""

    # Standard OpenPose 18 keypoint indices:
    # 0: Nose, 1: Neck, 2: RShoulder, 3: RElbow, 4: RWrist,
    # 5: LShoulder, 6: LElbow, 7: LWrist, 8: RHip, 9: RKnee,
    # 10: RAnkle, 11: LHip, 12: LKnee, 13: LAnkle, 14: REye,
    # 15: LEye, 16: REar, 17: LEar
    KEYPOINT_NAMES = [
        "nose", "neck", "right_shoulder", "right_elbow", "right_wrist",
        "left_shoulder", "left_elbow", "left_wrist", "right_hip", "right_knee",
        "right_ankle", "left_hip", "left_knee", "left_ankle", "right_eye",
        "left_eye", "right_ear", "left_ear",
    ]

    # Standard OpenPose 17 limb pairs (connecting joints)
    LIMB_PAIRS: List[Tuple[int, int]] = [
        (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7),
        (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
        (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)
    ]

    # Standard OpenPose RGB color palette
    DEFAULT_COLORS: List[List[int]] = [
        [255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0],
        [170, 255, 0], [85, 255, 0], [0, 255, 0], [0, 255, 85],
        [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255],
        [0, 0, 255], [85, 0, 255], [170, 0, 255], [255, 0, 255],
        [255, 0, 170], [255, 0, 85]
    ]

    # Mapping PyActionSprite JointType / names to OpenPose 18 indices
    JOINT_TO_OPENPOSE: Dict[str, int] = {
        "head": 0,
        "nose": 0,
        "neck": 1,
        "right_shoulder": 2,
        "right_elbow": 3,
        "right_hand": 4,
        "right_wrist": 4,
        "left_shoulder": 5,
        "left_elbow": 6,
        "left_hand": 7,
        "left_wrist": 7,
        "right_hip": 8,
        "right_knee": 9,
        "right_foot": 10,
        "right_ankle": 10,
        "left_hip": 11,
        "left_knee": 12,
        "left_foot": 13,
        "left_ankle": 13,
        "right_eye": 14,
        "left_eye": 15,
        "right_ear": 16,
        "left_ear": 17,
    }

    def __init__(
        self,
        limb_colors: Optional[List[List[int]]] = None,
        joint_colors: Optional[List[List[int]]] = None,
    ) -> None:
        """Initialize OpenPose renderer with standard or custom palettes."""
        self.limb_colors = limb_colors if limb_colors is not None else list(self.DEFAULT_COLORS)
        self.joint_colors = joint_colors if joint_colors is not None else list(self.DEFAULT_COLORS)
        self.limb_pairs = list(self.LIMB_PAIRS)
        self._fk = ForwardKinematics()

    def map_joints_to_openpose(
        self,
        joints: Union[Dict[str, Any], Dict[int, Tuple[float, float]]],
    ) -> Dict[int, Tuple[float, float]]:
        """Map generic character joint keypoints to OpenPose 18 indices.

        Args:
            joints: Dictionary mapping joint names or indices to coordinates or Keypoint objects.

        Returns:
            Dictionary mapping integer OpenPose indices (0..17) to (x, y) float coordinates.
        """
        mapped: Dict[int, Tuple[float, float]] = {}

        for k, v in joints.items():
            # Extract coordinate tuple (x, y)
            if isinstance(v, Keypoint):
                pt = (float(v.x), float(v.y))
            elif isinstance(v, (tuple, list, np.ndarray)) and len(v) >= 2:
                pt = (float(v[0]), float(v[1]))
            else:
                continue

            # Resolve index
            if isinstance(k, int) and 0 <= k < 18:
                mapped[k] = pt
            elif isinstance(k, JointType):
                norm_name = k.value.lower()
                if norm_name in self.JOINT_TO_OPENPOSE:
                    mapped[self.JOINT_TO_OPENPOSE[norm_name]] = pt
            elif isinstance(k, str):
                norm_name = k.strip().lower()
                if norm_name in self.JOINT_TO_OPENPOSE:
                    mapped[self.JOINT_TO_OPENPOSE[norm_name]] = pt

        return mapped

    def render_frame(
        self,
        keypoints: Union[Dict[str, Any], Dict[int, Tuple[float, float]]],
        canvas_size: Tuple[int, int] = (256, 256),
        thickness_scale: float = 1.0,
    ) -> np.ndarray:
        """Render a single OpenPose skeleton frame on a black background.

        Args:
            keypoints: Dictionary of joint coordinates.
            canvas_size: (width, height) in pixels.
            thickness_scale: Scaling factor for limb and joint rendering width.

        Returns:
            (H, W, 3) uint8 numpy array in RGB format.
        """
        width, height = canvas_size
        canvas = np.zeros((height, width, 3), dtype=np.uint8)

        mapped_kps = self.map_joints_to_openpose(keypoints)
        if not mapped_kps:
            return canvas

        min_dim = min(width, height)
        line_thickness = max(2, int(min_dim * 0.018 * thickness_scale))
        joint_radius = max(3, int(min_dim * 0.022 * thickness_scale))

        # 1. Render limbs
        for i, (idx1, idx2) in enumerate(self.limb_pairs):
            if idx1 in mapped_kps and idx2 in mapped_kps:
                pt1 = tuple(map(int, mapped_kps[idx1]))
                pt2 = tuple(map(int, mapped_kps[idx2]))
                color = self.limb_colors[i % len(self.limb_colors)]
                cv2.line(canvas, pt1, pt2, color, thickness=line_thickness, lineType=cv2.LINE_AA)

        # 2. Render joint circles
        for idx, pt in mapped_kps.items():
            if 0 <= idx < len(self.joint_colors):
                color = self.joint_colors[idx]
                center = tuple(map(int, pt))
                cv2.circle(canvas, center, joint_radius, color, thickness=-1, lineType=cv2.LINE_AA)

        return canvas

    def render_strip(
        self,
        frames_keypoints: List[Union[Dict[str, Any], Dict[int, Tuple[float, float]]]],
        frame_size: Tuple[int, int] = (256, 256),
        thickness_scale: float = 1.0,
    ) -> np.ndarray:
        """Render multi-frame OpenPose skeletons into a contiguous horizontal strip.

        Args:
            frames_keypoints: List of keypoint dicts for each frame.
            frame_size: (width, height) of each individual frame cell.
            thickness_scale: Scaling factor for lines and joints.

        Returns:
            (H, N * W, 3) uint8 RGB numpy array.
        """
        num_frames = len(frames_keypoints)
        w, h = frame_size
        strip = np.zeros((h, num_frames * w, 3), dtype=np.uint8)

        for k, kps in enumerate(frames_keypoints):
            cell = self.render_frame(kps, canvas_size=(w, h), thickness_scale=thickness_scale)
            strip[:, k * w : (k + 1) * w, :] = cell

        return strip

    def render_action_strip(
        self,
        rig: RigModel,
        action: Union[ActionType, str, BaseKinematicAction],
        number_of_frames: int = 8,
        frame_size: Optional[Tuple[int, int]] = None,
        thickness_scale: float = 1.0,
    ) -> np.ndarray:
        """Render a full action trajectory into an OpenPose strip canvas.

        Args:
            rig: RigModel containing character skeleton keypoints and bones.
            action: Target action to evaluate.
            number_of_frames: Number of animation frames (N >= 2).
            frame_size: Optional (width, height) for each frame cell. Defaults to character bbox or (256, 256).
            thickness_scale: Scaling factor for line and joint sizes.

        Returns:
            (H, N * W, 3) uint8 RGB numpy array.
        """
        # Resolve action instance
        if isinstance(action, (str, ActionType)):
            action_inst = ActionRegistry.get(action)
        else:
            action_inst = action

        # Resolve frame dimensions
        if frame_size is None:
            if rig.character_bbox is not None:
                _, _, bw, bh = rig.character_bbox
                dim = max(256, max(bw, bh) + 64)
                frame_size = (dim, dim)
            else:
                frame_size = (256, 256)

        # Sample trajectory poses
        poses = action_inst.get_trajectory(number_of_frames=number_of_frames)

        # Evaluate Forward Kinematics for each pose
        frames_kps: List[Dict[str, Tuple[float, float]]] = []
        for pose in poses:
            posed_kps, _ = self._fk.evaluate(rig, pose)
            frames_kps.append(posed_kps)

        return self.render_strip(
            frames_keypoints=frames_kps,
            frame_size=frame_size,
            thickness_scale=thickness_scale,
        )

    @staticmethod
    def to_pil(image_array: np.ndarray) -> Image.Image:
        """Convert uint8 RGB numpy array to PIL Image.

        Args:
            image_array: (H, W, 3) uint8 RGB array.

        Returns:
            PIL Image in 'RGB' mode.
        """
        return Image.fromarray(image_array, mode="RGB")

    @staticmethod
    def to_bytes(image_array: np.ndarray, format: str = "PNG") -> bytes:
        """Serialize RGB numpy array to image bytes.

        Args:
            image_array: (H, W, 3) uint8 RGB array.
            format: Image format ('PNG', 'JPEG', etc.).

        Returns:
            Encoded image bytes.
        """
        pil_img = Image.fromarray(image_array, mode="RGB")
        buffer = io.BytesIO()
        pil_img.save(buffer, format=format)
        return buffer.getvalue()


"""Procedural 2D character mesh deformation and frame rendering engine."""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.exceptions import KinematicError, RiggingError
from py_action_sprite.domain.models import (
    Bone,
    Frame,
    Keypoint,
    PoseTransform,
    RigModel,
    SquashStretchConfig,
)
from py_action_sprite.core.actions.base import BaseKinematicAction
from py_action_sprite.core.actions.registry import ActionRegistry
from py_action_sprite.core.actions.squash_stretch import SquashStretchEngine
from py_action_sprite.core.engines.base import IAnimationEngine
from py_action_sprite.core.rigging import build_rig


class ContinuousPhaseSampler:
    """Samples continuous mathematical phases t in [0, 1] with loop boundary guarantees."""

    def sample_phases(
        self,
        number_of_frames: int,
        is_looping: bool = True,
        endpoint: Optional[bool] = None,
    ) -> np.ndarray:
        """Sample normalized animation phases across N frames.

        For cyclic actions (is_looping=True, endpoint=False), samples t_k = k / N
        such that the phase transition from t_{N-1} to t_0 seamless completes a full cycle.

        Args:
            number_of_frames: Total number of frames N (must be >= 2).
            is_looping: Whether the action is cyclic and loops seamlessly.
            endpoint: Explicit override to include t=1.0 as the last sample.

        Returns:
            (N,) float32 array of phases in [0.0, 1.0].

        Raises:
            KinematicError: If number_of_frames < 2.
        """
        if number_of_frames < 2:
            raise KinematicError(
                f"number_of_frames must be >= 2, got {number_of_frames}"
            )

        use_endpoint = endpoint if endpoint is not None else False

        if use_endpoint:
            phases = np.linspace(0.0, 1.0, number_of_frames, dtype=np.float32)
        else:
            k = np.arange(number_of_frames, dtype=np.float32)
            phases = k / float(number_of_frames)

        return np.clip(phases, 0.0, 1.0)

    def verify_loop_continuity(
        self,
        action: BaseKinematicAction,
        tolerance: float = 1e-3,
    ) -> bool:
        """Verify whether an action satisfies seamless loop continuity (pose(0.0) == pose(1.0))."""
        pose_0 = action.get_pose(0.0)
        pose_1 = action.get_pose(1.0)

        # Check root offset
        if (
            abs(pose_0.root_offset[0] - pose_1.root_offset[0]) > tolerance
            or abs(pose_0.root_offset[1] - pose_1.root_offset[1]) > tolerance
        ):
            return False

        # Check joint rotations
        all_joints = set(pose_0.joint_rotations.keys()) | set(pose_1.joint_rotations.keys())
        for joint in all_joints:
            r0 = pose_0.joint_rotations.get(joint, 0.0)
            r1 = pose_1.joint_rotations.get(joint, 0.0)
            diff = abs(r0 - r1) % 360.0
            if diff > 180.0:
                diff = 360.0 - diff
            if diff > tolerance:
                return False

        return True

    def sample_trajectory(
        self,
        action: BaseKinematicAction,
        number_of_frames: int,
        endpoint: Optional[bool] = None,
        squash_engine: Optional[Any] = None,
    ) -> List[PoseTransform]:
        """Sample a discrete trajectory of N animation frames for an action."""
        if number_of_frames < 2:
            raise KinematicError(
                f"number_of_frames must be >= 2, got {number_of_frames}"
            )

        return action.get_trajectory(
            number_of_frames=number_of_frames,
            endpoint=endpoint,
            squash_engine=squash_engine,
        )


class ForwardKinematics:
    """Evaluates Forward Kinematics (FK) for a 2D skeletal hierarchy."""

    BONE_JOINT_MAP: Dict[str, str] = {
        "spine": "torso",
        "neck": "neck",
        "head": "head",
        "left_upper_arm": "left_shoulder",
        "left_forearm": "left_elbow",
        "right_upper_arm": "right_shoulder",
        "right_forearm": "right_elbow",
        "left_thigh": "left_hip",
        "left_shin": "left_knee",
        "right_thigh": "right_hip",
        "right_shin": "right_knee",
    }

    def _get_bone_local_angle(
        self, bone: Bone, rotations: Dict[str, float]
    ) -> float:
        """Resolve the local rotation angle for a bone from joint rotations dict."""
        if bone.name in rotations:
            return math.radians(float(rotations[bone.name]))

        if bone.name in self.BONE_JOINT_MAP:
            mapped_joint = self.BONE_JOINT_MAP[bone.name]
            if mapped_joint in rotations:
                return math.radians(float(rotations[mapped_joint]))

        # Fallback to parent joint if not root/torso
        if bone.parent_joint in rotations and bone.parent_joint not in ("root", "pelvis", "torso"):
            return math.radians(float(rotations[bone.parent_joint]))

        # Fallback to child joint if not connector limb joints
        if bone.child_joint in rotations and bone.child_joint not in (
            "left_shoulder", "right_shoulder", "left_hip", "right_hip"
        ):
            return math.radians(float(rotations[bone.child_joint]))

        return 0.0

    def evaluate(
        self,
        rig: RigModel,
        pose: PoseTransform,
    ) -> Tuple[Dict[str, np.ndarray], List[Tuple[np.ndarray, np.ndarray]]]:
        """Evaluate Forward Kinematics for all joints and bone transforms.

        Args:
            rig: RigModel containing skeleton keypoints and bones.
            pose: PoseTransform specifying joint rotations, root offset, and scale.

        Returns:
            Tuple of:
                posed_keypoints: Dict mapping joint name to posed (x, y) coordinates.
                bone_transforms: List of (R, t) tuples for each bone in rig.bones,
                                 where R is (2, 2) rotation and t is (2,) translation.
        """
        root_name = rig.root_keypoint if rig.root_keypoint in rig.keypoints else "root"
        if root_name not in rig.keypoints and rig.keypoints:
            root_name = next(iter(rig.keypoints.keys()))

        rotations = pose.joint_rotations
        dx, dy = pose.root_offset
        sx, sy = pose.scale

        posed_keypoints: Dict[str, np.ndarray] = {}
        joint_orientations: Dict[str, float] = {}

        # 1. Initialize root joint
        if root_name in rig.keypoints:
            root_kp = rig.keypoints[root_name]
            root_rest_pos = np.array([root_kp.x, root_kp.y], dtype=np.float32)
            root_posed_pos = np.array([root_kp.x + dx, root_kp.y + dy], dtype=np.float32)
            posed_keypoints[root_name] = root_posed_pos

            root_rot_deg = float(rotations.get(root_name, rotations.get("pelvis", 0.0)))
            joint_orientations[root_name] = math.radians(root_rot_deg)

        # 2. Breadth-First / Topological traversal of bones
        bone_transforms: List[Tuple[np.ndarray, np.ndarray]] = []
        processed_bones: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        # Map bones by index
        num_bones = len(rig.bones)
        remaining_indices = set(range(num_bones))

        # Iteratively solve bones whose parent joint is already posed
        max_iterations = num_bones + 5
        iteration = 0
        while remaining_indices and iteration < max_iterations:
            iteration += 1
            progress = False

            for b_idx in list(remaining_indices):
                bone = rig.bones[b_idx]
                p_name = bone.parent_joint
                c_name = bone.child_joint

                if p_name not in posed_keypoints:
                    continue

                p_posed = posed_keypoints[p_name]
                p_rest = np.array(
                    [rig.keypoints[p_name].x, rig.keypoints[p_name].y], dtype=np.float32
                )
                c_rest = np.array(
                    [rig.keypoints[c_name].x, rig.keypoints[c_name].y], dtype=np.float32
                )
                v_rest = c_rest - p_rest

                p_orient = joint_orientations.get(p_name, 0.0)
                local_angle = self._get_bone_local_angle(bone, rotations)
                global_angle = p_orient + local_angle

                cos_a = math.cos(global_angle)
                sin_a = math.sin(global_angle)
                R = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)

                c_posed = p_posed + (R @ v_rest)
                posed_keypoints[c_name] = c_posed
                joint_orientations[c_name] = global_angle

                t = p_posed - (R @ p_rest)
                processed_bones[b_idx] = (R, t)
                remaining_indices.remove(b_idx)
                progress = True

            if not progress:
                # Disconnected bone or missing parent: fallback to root
                for b_idx in list(remaining_indices):
                    bone = rig.bones[b_idx]
                    p_name = bone.parent_joint
                    c_name = bone.child_joint
                    if p_name in rig.keypoints:
                        p_rest = np.array([rig.keypoints[p_name].x, rig.keypoints[p_name].y], dtype=np.float32)
                        p_posed = p_rest + np.array([dx, dy], dtype=np.float32)
                        posed_keypoints[p_name] = p_posed
                        joint_orientations[p_name] = 0.0
                    if c_name in rig.keypoints:
                        c_rest = np.array([rig.keypoints[c_name].x, rig.keypoints[c_name].y], dtype=np.float32)
                        c_posed = c_rest + np.array([dx, dy], dtype=np.float32)
                        posed_keypoints[c_name] = c_posed
                        joint_orientations[c_name] = 0.0
                    R = np.eye(2, dtype=np.float32)
                    t = np.array([dx, dy], dtype=np.float32)
                    processed_bones[b_idx] = (R, t)
                    remaining_indices.remove(b_idx)
                break

        # Reconstruct ordered bone transforms list matching rig.bones order
        for b_idx in range(num_bones):
            bone_transforms.append(
                processed_bones.get(b_idx, (np.eye(2, dtype=np.float32), np.array([dx, dy], dtype=np.float32)))
            )

        # 3. Apply secondary squash and stretch scaling around posed root pivot
        if (sx != 1.0 or sy != 1.0) and root_name in posed_keypoints:
            root_pivot = posed_keypoints[root_name].copy()
            scale_diag = np.array([sx, sy], dtype=np.float32)

            for kp_name in posed_keypoints:
                if kp_name != root_name:
                    offset = posed_keypoints[kp_name] - root_pivot
                    posed_keypoints[kp_name] = root_pivot + offset * scale_diag

        return posed_keypoints, bone_transforms


class ProceduralMeshEngine(IAnimationEngine):
    """Procedural 2D character mesh deformation and frame rendering engine."""

    name = "procedural"

    def __init__(self, render_mode: str = "affine") -> None:
        """Initialize procedural mesh engine.

        Args:
            render_mode: Rendering backend ('affine' for fast piece-wise OpenCV warpAffine,
                         or 'remap' for dense inverse bilinear mapping).
        """
        self.render_mode = render_mode
        self._fk = ForwardKinematics()
        self._phase_sampler = ContinuousPhaseSampler()

    def _load_rgba_image(
        self, image: Union[np.ndarray, Image.Image, Path, str]
    ) -> np.ndarray:
        """Normalize any image input to uint8 RGBA numpy array."""
        if isinstance(image, (str, Path)):
            img_path = Path(image)
            if not img_path.exists():
                raise RiggingError(f"Character image file does not exist: {img_path}")
            pil_img = Image.open(img_path).convert("RGBA")
            return np.array(pil_img, dtype=np.uint8)
        elif isinstance(image, Image.Image):
            pil_img = image if image.mode == "RGBA" else image.convert("RGBA")
            return np.array(pil_img, dtype=np.uint8)
        elif isinstance(image, np.ndarray):
            if image.ndim == 2:
                # Grayscale mask to RGBA
                return np.dstack([image, image, image, (image > 0).astype(np.uint8) * 255])
            elif image.ndim == 3 and image.shape[2] == 4:
                return image.astype(np.uint8)
            elif image.ndim == 3 and image.shape[2] == 3:
                # RGB to RGBA
                alpha = np.full((image.shape[0], image.shape[1]), 255, dtype=np.uint8)
                return np.dstack([image, alpha]).astype(np.uint8)
            else:
                raise RiggingError(f"Unsupported image array shape: {image.shape}")
        else:
            raise RiggingError(f"Unsupported image type: {type(image)}")

    def deform_mesh(
        self,
        rig: RigModel,
        pose: PoseTransform,
    ) -> np.ndarray:
        """Deform 2D character mesh vertices given a skeletal pose transform using LBS.

        Args:
            rig: RigModel containing skeleton keypoints, bones, mesh, and skinning weights.
            pose: PoseTransform specifying joint rotations, root offset, and scale.

        Returns:
            (V, 2) float32 array of deformed vertex coordinates.

        Raises:
            RiggingError: If rig does not contain vertices, triangles, or skinning weights.
        """
        if not rig.has_mesh or rig.skinning_weights is None:
            raise RiggingError("RigModel does not contain a valid triangular mesh or skinning weights")

        posed_keypoints, bone_transforms = self._fk.evaluate(rig, pose)

        V_src = rig.vertices.astype(np.float32)
        weights = rig.skinning_weights.astype(np.float32)
        num_v = len(V_src)
        num_b = len(rig.bones)

        if num_b == 0 or weights.shape[1] != num_b:
            # Fallback if no bones
            dx, dy = pose.root_offset
            return V_src + np.array([dx, dy], dtype=np.float32)

        # Linear Blend Skinning:
        # For each bone b, compute V_b = V_src @ R_b^T + t_b
        # V_deformed = sum_b (weights[:, b, None] * V_b)
        transformed_per_bone = np.zeros((num_v, num_b, 2), dtype=np.float32)

        for b_idx in range(num_b):
            R, t = bone_transforms[b_idx]
            transformed_per_bone[:, b_idx, :] = (V_src @ R.T) + t

        V_deformed = np.sum(transformed_per_bone * weights[:, :, np.newaxis], axis=1)

        # Apply secondary squash and stretch scaling around posed root pivot
        sx, sy = pose.scale
        if (sx != 1.0 or sy != 1.0) and rig.root_keypoint in posed_keypoints:
            root_pivot = posed_keypoints[rig.root_keypoint]
            V_deformed[:, 0] = root_pivot[0] + sx * (V_deformed[:, 0] - root_pivot[0])
            V_deformed[:, 1] = root_pivot[1] + sy * (V_deformed[:, 1] - root_pivot[1])

        return V_deformed.astype(np.float32)

    def render_frame(
        self,
        image: Union[np.ndarray, Image.Image, Path, str],
        rig: RigModel,
        pose: PoseTransform,
        canvas_size: Optional[Tuple[int, int]] = None,
        frame_index: int = 0,
        duration_ms: float = 83.33,
    ) -> Frame:
        """Render a single deformed character animation frame.

        Args:
            image: Source character RGBA image.
            rig: RigModel containing skeleton and deformable mesh.
            pose: PoseTransform for the target frame.
            canvas_size: Optional (width, height) output canvas dimensions.
            frame_index: Index of the frame in the animation sequence.
            duration_ms: Playback duration of this frame in milliseconds.

        Returns:
            Rendered Frame domain object.
        """
        src_rgba = self._load_rgba_image(image)
        h_src, w_src = src_rgba.shape[:2]

        if canvas_size is not None:
            w_dst, h_dst = canvas_size
        else:
            w_dst, h_dst = w_src, h_src

        # Deform vertices
        V_dst = self.deform_mesh(rig, pose)
        V_src = rig.vertices.astype(np.float32)
        triangles = rig.triangles

        canvas = np.zeros((h_dst, w_dst, 4), dtype=np.uint8)

        if self.render_mode == "remap":
            # Dense inverse bilinear remap mapping
            map_x = np.full((h_dst, w_dst), -1.0, dtype=np.float32)
            map_y = np.full((h_dst, w_dst), -1.0, dtype=np.float32)

            for tri in triangles:
                pts_src = V_src[tri]
                pts_dst = V_dst[tri]

                min_x_d = max(0, int(np.floor(np.min(pts_dst[:, 0]))))
                max_x_d = min(w_dst - 1, int(np.ceil(np.max(pts_dst[:, 0]))))
                min_y_d = max(0, int(np.floor(np.min(pts_dst[:, 1]))))
                max_y_d = min(h_dst - 1, int(np.ceil(np.max(pts_dst[:, 1]))))

                bw_d = max_x_d - min_x_d + 1
                bh_d = max_y_d - min_y_d + 1
                if bw_d <= 0 or bh_d <= 0:
                    continue

                try:
                    M_inv = cv2.getAffineTransform(
                        pts_dst[:3].astype(np.float32), pts_src[:3].astype(np.float32)
                    )
                except cv2.error:
                    continue

                tri_poly = np.int32(pts_dst - np.array([min_x_d, min_y_d]))
                mask_patch = np.zeros((bh_d, bw_d), dtype=np.uint8)
                cv2.fillConvexPoly(mask_patch, tri_poly, 255)

                y_idxs, x_idxs = np.nonzero(mask_patch)
                if len(x_idxs) == 0:
                    continue

                canvas_x = x_idxs.astype(np.float32) + min_x_d
                canvas_y = y_idxs.astype(np.float32) + min_y_d

                src_x = M_inv[0, 0] * canvas_x + M_inv[0, 1] * canvas_y + M_inv[0, 2]
                src_y = M_inv[1, 0] * canvas_x + M_inv[1, 1] * canvas_y + M_inv[1, 2]

                map_x[min_y_d + y_idxs, min_x_d + x_idxs] = src_x
                map_y[min_y_d + y_idxs, min_x_d + x_idxs] = src_y

            canvas = cv2.remap(
                src_rgba,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )
        else:
            # Piece-wise affine warp for each triangle
            for tri in triangles:
                pts_src = V_src[tri]
                pts_dst = V_dst[tri]

                # Bounding box of destination triangle
                min_x_d = max(0, int(np.floor(np.min(pts_dst[:, 0]))))
                max_x_d = min(w_dst - 1, int(np.ceil(np.max(pts_dst[:, 0]))))
                min_y_d = max(0, int(np.floor(np.min(pts_dst[:, 1]))))
                max_y_d = min(h_dst - 1, int(np.ceil(np.max(pts_dst[:, 1]))))

                bw_d = max_x_d - min_x_d + 1
                bh_d = max_y_d - min_y_d + 1
                if bw_d <= 0 or bh_d <= 0:
                    continue

                # Bounding box of source triangle
                min_x_s = max(0, int(np.floor(np.min(pts_src[:, 0]))))
                max_x_s = min(w_src - 1, int(np.ceil(np.max(pts_src[:, 0]))))
                min_y_s = max(0, int(np.floor(np.min(pts_src[:, 1]))))
                max_y_s = min(h_src - 1, int(np.ceil(np.max(pts_src[:, 1]))))

                bw_s = max_x_s - min_x_s + 1
                bh_s = max_y_s - min_y_s + 1
                if bw_s <= 0 or bh_s <= 0:
                    continue

                src_crop = src_rgba[min_y_s : max_y_s + 1, min_x_s : max_x_s + 1]

                pts_s_rel = pts_src - np.array([min_x_s, min_y_s], dtype=np.float32)
                pts_d_rel = pts_dst - np.array([min_x_d, min_y_d], dtype=np.float32)

                try:
                    M = cv2.getAffineTransform(pts_s_rel[:3], pts_d_rel[:3])
                    warped_patch = cv2.warpAffine(
                        src_crop,
                        M,
                        (bw_d, bh_d),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT_101,
                    )
                except cv2.error:
                    # Degenerate collinear triangle, skip
                    continue

                mask = np.zeros((bh_d, bw_d), dtype=np.uint8)
                cv2.fillConvexPoly(mask, np.int32(pts_d_rel), 255)

                mask_bool = mask > 0
                canvas_region = canvas[min_y_d : max_y_d + 1, min_x_d : max_x_d + 1]
                canvas_region[mask_bool] = warped_patch[mask_bool]

        # Compute bounding box of character in rendered frame
        alpha = canvas[:, :, 3]
        pts = np.argwhere(alpha > 10)
        if len(pts) > 0:
            y_min, x_min = pts.min(axis=0)
            y_max, x_max = pts.max(axis=0)
            bbox = (int(x_min), int(y_min), int(x_max - x_min + 1), int(y_max - y_min + 1))
        else:
            bbox = None

        timestamp = (frame_index * duration_ms) / 1000.0

        return Frame(
            index=frame_index,
            image=canvas,
            bbox=bbox,
            anchor_offset=pose.root_offset,
            timestamp=timestamp,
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
        """Generate a complete multi-frame animation sequence.

        Args:
            image: Source character image.
            action: Target action to generate.
            number_of_frames: Number of animation frames (N >= 2).
            rig: Optional pre-built RigModel. If None, built automatically.
            canvas_size: Optional uniform frame dimensions (w, h).
            fps: Frame rate for timing calculations.
            squash_stretch: Whether to apply secondary squash & stretch physics.
            squash_config: Optional custom squash/stretch configuration.

        Returns:
            List of Frame domain objects of length N.
        """
        if number_of_frames < 2:
            raise KinematicError(
                f"number_of_frames must be >= 2, got {number_of_frames}"
            )

        # 1. Resolve rig
        if rig is None:
            rig = build_rig(image)

        # 2. Resolve action
        if isinstance(action, (str, ActionType)):
            action_inst = ActionRegistry.get(action)
        elif isinstance(action, BaseKinematicAction):
            action_inst = action
        else:
            raise KinematicError(f"Unsupported action type: {type(action)}")

        # 3. Resolve secondary physics (Squash & Stretch)
        squash_engine = None
        if squash_stretch:
            cfg = squash_config or SquashStretchConfig()
            squash_engine = SquashStretchEngine(cfg)

        # 4. Sample discrete trajectory
        trajectory = self._phase_sampler.sample_trajectory(
            action=action_inst,
            number_of_frames=number_of_frames,
            squash_engine=squash_engine,
        )

        # 5. Render frames
        duration_ms = 1000.0 / float(max(1, fps))
        frames: List[Frame] = []

        for k, pose in enumerate(trajectory):
            frame = self.render_frame(
                image=image,
                rig=rig,
                pose=pose,
                canvas_size=canvas_size,
                frame_index=k,
                duration_ms=duration_ms,
            )
            frames.append(frame)

        return frames


# Class alias for backward and naming compatibility
ProceduralMeshRenderer = ProceduralMeshEngine

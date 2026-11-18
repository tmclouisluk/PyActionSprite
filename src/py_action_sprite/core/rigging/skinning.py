"""Linear Blend Skinning (LBS) bone weight computation for 2D character meshes."""

from typing import Dict, List, Optional

import numpy as np

from py_action_sprite.domain.exceptions import RiggingError
from py_action_sprite.domain.models import Bone, Keypoint


class SkinningWeights:
    """Computes Linear Blend Skinning (LBS) bone weights via Euclidean distance falloff."""

    def __init__(
        self,
        falloff_power: float = 2.0,
        max_influences: Optional[int] = None,
        epsilon: float = 1e-4,
    ) -> None:
        self.falloff_power = falloff_power
        self.max_influences = max_influences
        self.epsilon = epsilon

    def _point_to_segment_distance(
        self, points: np.ndarray, a: np.ndarray, b: np.ndarray
    ) -> np.ndarray:
        """Compute the shortest Euclidean distance from an array of 2D points (V, 2) to segment AB."""
        ab = b - a
        l2 = np.dot(ab, ab)
        if l2 < 1e-8:
            # Degenerate bone segment (parent and child coincident)
            return np.linalg.norm(points - a, axis=1)

        ap = points - a
        # Projection factor t in [0, 1]
        t = np.clip(np.sum(ap * ab, axis=1) / l2, 0.0, 1.0)
        # Closest point on segment
        closest = a + t[:, np.newaxis] * ab
        return np.linalg.norm(points - closest, axis=1)

    def compute_weights(
        self,
        vertices: np.ndarray,
        bones: List[Bone],
        keypoints: Dict[str, Keypoint],
    ) -> np.ndarray:
        """Calculate LBS skinning weights for every vertex with respect to all bones.

        Args:
            vertices: (V, 2) array of vertex coordinates.
            bones: List of Bone objects.
            keypoints: Dict mapping joint names to Keypoint objects.

        Returns:
            (V, B) float32 array of normalized skinning weights satisfying partition of unity.
        """
        if vertices is None or len(vertices) == 0:
            raise RiggingError("Vertices array cannot be empty")
        if not bones:
            raise RiggingError("Bones list cannot be empty")

        num_vertices = len(vertices)
        num_bones = len(bones)

        weights = np.zeros((num_vertices, num_bones), dtype=np.float32)

        for b_idx, bone in enumerate(bones):
            if bone.parent_joint not in keypoints or bone.child_joint not in keypoints:
                raise RiggingError(
                    f"Bone '{bone.name}' references missing keypoints: "
                    f"'{bone.parent_joint}' -> '{bone.child_joint}'"
                )
            p_joint = keypoints[bone.parent_joint]
            c_joint = keypoints[bone.child_joint]

            a = np.array([p_joint.x, p_joint.y], dtype=np.float32)
            b = np.array([c_joint.x, c_joint.y], dtype=np.float32)

            dists = self._point_to_segment_distance(vertices, a, b)
            # Inverse distance weighting
            w = 1.0 / np.power(dists + self.epsilon, self.falloff_power)
            weights[:, b_idx] = w

        # Sparsification: Limit max active influences per vertex if requested
        if self.max_influences is not None and self.max_influences < num_bones:
            for v_idx in range(num_vertices):
                row = weights[v_idx]
                top_indices = np.argsort(row)[-self.max_influences :]
                mask = np.zeros(num_bones, dtype=bool)
                mask[top_indices] = True
                weights[v_idx, ~mask] = 0.0

        # Partition of Unity normalization: Ensure sum of weights for each vertex is 1.0
        row_sums = np.sum(weights, axis=1, keepdims=True)
        # Avoid division by zero
        row_sums[row_sums < 1e-12] = 1.0
        weights = weights / row_sums

        return weights.astype(np.float32)


# Class alias for backward and naming compatibility
SkinningEngine = SkinningWeights

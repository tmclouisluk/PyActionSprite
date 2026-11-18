"""2D boundary contour extraction and constrained Delaunay mesh generator."""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import Delaunay

from py_action_sprite.domain.exceptions import RiggingError
from py_action_sprite.domain.models import Keypoint


class ContourExtractor:
    """Extracts external character boundary polygon using OpenCV and Douglas-Peucker simplification."""

    def __init__(
        self,
        alpha_threshold: int = 10,
        epsilon_factor: float = 0.005,
        min_contour_area: float = 50.0,
    ) -> None:
        self.alpha_threshold = alpha_threshold
        self.epsilon_factor = epsilon_factor
        self.min_contour_area = min_contour_area

    def _load_mask(
        self, image: Union[np.ndarray, Image.Image, Path, str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert input image into (rgba_array, binary_mask)."""
        if isinstance(image, (str, Path)):
            img_path = Path(image)
            if not img_path.exists():
                raise RiggingError(f"Image file does not exist: {img_path}")
            try:
                pil_img = Image.open(img_path).convert("RGBA")
            except Exception as e:
                raise RiggingError(f"Failed to open image file '{img_path}': {e}") from e
            rgba = np.array(pil_img, dtype=np.uint8)
        elif isinstance(image, Image.Image):
            pil_img = image if image.mode == "RGBA" else image.convert("RGBA")
            rgba = np.array(pil_img, dtype=np.uint8)
        elif isinstance(image, np.ndarray):
            if image.ndim == 2:
                # Grayscale mask
                mask = (image > self.alpha_threshold).astype(np.uint8) * 255
                rgba = np.dstack([image, image, image, mask])
                return rgba, mask
            elif image.ndim == 3 and image.shape[2] == 4:
                rgba = image
            elif image.ndim == 3 and image.shape[2] == 3:
                # RGB image without alpha: treat non-zero pixels as foreground
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                mask = (gray > self.alpha_threshold).astype(np.uint8) * 255
                rgba = np.dstack([image, mask])
                return rgba, mask
            else:
                raise RiggingError(f"Unsupported image array shape: {image.shape}")
        else:
            raise RiggingError(f"Unsupported image type: {type(image)}")

        alpha = rgba[:, :, 3]
        mask = (alpha > self.alpha_threshold).astype(np.uint8) * 255
        return rgba, mask

    def extract(
        self, image: Union[np.ndarray, Image.Image, Path, str]
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Extract simplified polygon coordinates and bounding box (x, y, w, h).

        Returns:
            Tuple of:
                polygon: np.ndarray of shape (N, 2) in float32 format
                bbox: Tuple of (x, y, width, height)
        """
        _, mask = self._load_mask(image)

        if np.count_nonzero(mask) == 0:
            raise RiggingError("No foreground character silhouette found in image alpha channel")

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise RiggingError("No foreground character silhouette found in image alpha channel")

        # Find largest contour by area
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        if area < self.min_contour_area:
            raise RiggingError(
                f"Contour area {area:.1f} below minimum threshold {self.min_contour_area}"
            )

        # Simplify with Douglas-Peucker algorithm
        arc_len = cv2.arcLength(largest_contour, True)
        epsilon = self.epsilon_factor * arc_len
        approx = cv2.approxPolyDP(largest_contour, epsilon, True)

        # Fallback if approximation over-simplified
        if len(approx) < 4:
            approx = cv2.approxPolyDP(largest_contour, 0.001 * arc_len, True)
        if len(approx) < 4:
            approx = largest_contour

        polygon = approx.reshape(-1, 2).astype(np.float32)
        bbox = tuple(cv2.boundingRect(largest_contour))
        return polygon, bbox


class DelaunayMeshGenerator:
    """Generates constrained 2D Delaunay triangular mesh inside character silhouette."""

    def __init__(
        self,
        grid_step: int = 25,
        boundary_subsample_dist: float = 20.0,
        min_interior_dist: float = 2.0,
    ) -> None:
        self.grid_step = grid_step
        self.boundary_subsample_dist = boundary_subsample_dist
        self.min_interior_dist = min_interior_dist

    def generate_mesh(
        self,
        contour: np.ndarray,
        mask: np.ndarray,
        keypoints: Optional[Dict[str, Keypoint]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate constrained 2D triangle mesh (vertices, triangles) filtered by silhouette mask.

        Args:
            contour: (N, 2) array of boundary polygon vertices.
            mask: (H, W) uint8 binary alpha mask.
            keypoints: Optional mapping of anatomical keypoints to embed into the mesh.

        Returns:
            vertices: (V, 2) float32 array of 2D vertex coordinates.
            triangles: (T, 3) int32 array of vertex indices forming triangles.
        """
        if len(contour) < 3:
            raise RiggingError("Contour must have at least 3 points to generate a mesh")

        h_mask, w_mask = mask.shape[:2]
        pts_list = []

        # 1. Subsample boundary edges to avoid disproportionately long exterior edges
        num_contour = len(contour)
        for i in range(num_contour):
            p1 = contour[i]
            p2 = contour[(i + 1) % num_contour]
            pts_list.append(p1)
            edge_len = np.linalg.norm(p2 - p1)
            if edge_len > self.boundary_subsample_dist:
                n_sub = int(np.ceil(edge_len / self.boundary_subsample_dist))
                for s in range(1, n_sub):
                    t = s / n_sub
                    interp_p = p1 + t * (p2 - p1)
                    pts_list.append(interp_p)

        # 2. Keypoints: Embed anatomical keypoints if they reside inside the silhouette
        if keypoints:
            for kp in keypoints.values():
                kx, ky = float(kp.x), float(kp.y)
                ix, iy = int(round(kx)), int(round(ky))
                if 0 <= iy < h_mask and 0 <= ix < w_mask:
                    if mask[iy, ix] > 0:
                        pts_list.append(np.array([kx, ky], dtype=np.float32))

        # 3. Interior grid points inside character silhouette
        min_x = np.min(contour[:, 0])
        max_x = np.max(contour[:, 0])
        min_y = np.min(contour[:, 1])
        max_y = np.max(contour[:, 1])

        step = max(5, self.grid_step)
        x_grid = np.arange(min_x + step / 2, max_x, step)
        y_grid = np.arange(min_y + step / 2, max_y, step)

        contour_f32 = contour.astype(np.float32)
        for gy in y_grid:
            iy = int(round(gy))
            if not (0 <= iy < h_mask):
                continue
            for gx in x_grid:
                ix = int(round(gx))
                if not (0 <= ix < w_mask):
                    continue
                if mask[iy, ix] > 0:
                    dist = cv2.pointPolygonTest(contour_f32, (float(gx), float(gy)), True)
                    if dist >= self.min_interior_dist:
                        pts_list.append(np.array([gx, gy], dtype=np.float32))

        # Convert to numpy and deduplicate close points
        raw_pts = np.array(pts_list, dtype=np.float32)
        if len(raw_pts) < 3:
            raise RiggingError("Not enough candidate points to construct Delaunay triangulation")

        # Deduplicate points within 1.0 pixel distance
        unique_pts = []
        for p in raw_pts:
            if not unique_pts:
                unique_pts.append(p)
            else:
                dists = np.linalg.norm(np.array(unique_pts) - p, axis=1)
                if np.min(dists) >= 1.0:
                    unique_pts.append(p)

        points = np.array(unique_pts, dtype=np.float32)
        if len(points) < 3:
            raise RiggingError("Not enough unique points to construct Delaunay triangulation")

        # 4. Delaunay Triangulation
        try:
            delaunay = Delaunay(points)
        except Exception as e:
            raise RiggingError(f"Delaunay triangulation failed: {e}") from e

        # 5. Constrained silhouette filtering: Keep only triangles lying inside silhouette
        valid_triangles = []
        for tri in delaunay.simplices:
            v_tri = points[tri]
            # Centroid check
            centroid = np.mean(v_tri, axis=0)
            cx, cy = int(round(centroid[0])), int(round(centroid[1]))

            if 0 <= cy < h_mask and 0 <= cx < w_mask:
                if mask[cy, cx] > 0:
                    # Also test point-in-polygon for centroid
                    poly_dist = cv2.pointPolygonTest(contour_f32, (float(centroid[0]), float(centroid[1])), False)
                    if poly_dist >= 0:
                        valid_triangles.append(tri)

        if not valid_triangles:
            raise RiggingError("Failed to generate valid mesh: no triangles remained after silhouette filtering")

        valid_triangles = np.array(valid_triangles, dtype=np.int32)

        # 6. Re-index vertices to remove unused points
        used_indices = np.unique(valid_triangles)
        index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(used_indices)}

        new_vertices = points[used_indices].astype(np.float32)
        new_triangles = np.zeros_like(valid_triangles, dtype=np.int32)
        for i in range(len(valid_triangles)):
            for j in range(3):
                new_triangles[i, j] = index_map[valid_triangles[i, j]]

        return new_vertices, new_triangles


# Class alias for backward and naming compatibility
MeshGenerator = DelaunayMeshGenerator

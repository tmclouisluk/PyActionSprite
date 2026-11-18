"""Unit tests for ContourExtractor and DelaunayMeshGenerator (Phase 3)."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import pytest

from py_action_sprite.domain.exceptions import RiggingError
from py_action_sprite.domain.models import Keypoint
from py_action_sprite.core.rigging.mesh_generator import (
    ContourExtractor,
    DelaunayMeshGenerator,
    MeshGenerator,
)


@pytest.fixture
def synthetic_rect_image() -> np.ndarray:
    """Generate a 200x200 RGBA image with a 100x120 solid rectangle in the center."""
    img = np.zeros((200, 200, 4), dtype=np.uint8)
    # Rectangle from (40, 50) to (160, 150)
    img[50:150, 40:160, 0:3] = 200
    img[50:150, 40:160, 3] = 255
    return img


@pytest.fixture
def synthetic_u_shape_image() -> np.ndarray:
    """Generate a 200x200 RGBA image with a concave U-shape to test triangle filtering."""
    img = np.zeros((200, 200, 4), dtype=np.uint8)
    # Left bar
    img[30:170, 30:70, :] = [255, 0, 0, 255]
    # Right bar
    img[30:170, 130:170, :] = [255, 0, 0, 255]
    # Bottom connector
    img[130:170, 70:130, :] = [255, 0, 0, 255]
    # Center (70:130, 30:130) is empty concavity
    return img


@pytest.fixture
def fox_image_path() -> Path:
    """Path to the benchmark fox_after.png character."""
    path = Path("examples/fox_after.png")
    assert path.exists(), f"Benchmark asset not found at {path}"
    return path


class TestContourExtractor:
    """Tests for alpha boundary polygon extraction and simplification."""

    def test_extract_contour_from_synthetic_rectangle(self, synthetic_rect_image):
        extractor = ContourExtractor(alpha_threshold=10, epsilon_factor=0.01)
        polygon, bbox = extractor.extract(synthetic_rect_image)

        assert isinstance(polygon, np.ndarray)
        assert polygon.ndim == 2
        assert polygon.shape[1] == 2
        assert len(polygon) >= 4  # At least 4 corners of rectangle

        x, y, w, h = bbox
        assert 38 <= x <= 42
        assert 48 <= y <= 52
        assert 118 <= w <= 122
        assert 98 <= h <= 102

    def test_extract_contour_from_pil_image(self, synthetic_rect_image):
        pil_img = Image.fromarray(synthetic_rect_image)
        extractor = ContourExtractor()
        polygon, bbox = extractor.extract(pil_img)

        assert len(polygon) >= 4
        assert bbox[2] > 0 and bbox[3] > 0

    def test_extract_contour_from_file_path(self, fox_image_path):
        extractor = ContourExtractor()
        polygon, bbox = extractor.extract(fox_image_path)

        assert isinstance(polygon, np.ndarray)
        assert len(polygon) > 10
        x, y, w, h = bbox
        assert w > 100 and h > 100

    def test_douglas_peucker_simplification_reduces_vertices(self, fox_image_path):
        fine_extractor = ContourExtractor(epsilon_factor=0.001)
        coarse_extractor = ContourExtractor(epsilon_factor=0.02)

        poly_fine, _ = fine_extractor.extract(fox_image_path)
        poly_coarse, _ = coarse_extractor.extract(fox_image_path)

        assert len(poly_fine) > len(poly_coarse)
        assert len(poly_coarse) >= 4

    def test_extract_empty_alpha_raises_rigging_error(self):
        empty_img = np.zeros((100, 100, 4), dtype=np.uint8)
        extractor = ContourExtractor()
        with pytest.raises(RiggingError, match="No foreground character silhouette found"):
            extractor.extract(empty_img)

    def test_extract_tiny_noise_below_min_area_raises_rigging_error(self):
        tiny_img = np.zeros((100, 100, 4), dtype=np.uint8)
        tiny_img[10:12, 10:12, 3] = 255  # 4 pixels only
        extractor = ContourExtractor(min_contour_area=50.0)
        with pytest.raises(RiggingError, match="Contour area .* below minimum threshold"):
            extractor.extract(tiny_img)

    def test_extract_contour_from_grayscale_mask(self, synthetic_rect_image):
        mask = synthetic_rect_image[:, :, 3]
        extractor = ContourExtractor()
        polygon, bbox = extractor.extract(mask)
        assert len(polygon) >= 4
        assert bbox[2] > 0 and bbox[3] > 0

    def test_extract_contour_from_rgb_image(self, synthetic_rect_image):
        rgb = synthetic_rect_image[:, :, :3]
        extractor = ContourExtractor()
        polygon, bbox = extractor.extract(rgb)
        assert len(polygon) >= 4
        assert bbox[2] > 0 and bbox[3] > 0

    def test_extract_invalid_shape_raises_rigging_error(self):
        extractor = ContourExtractor()
        with pytest.raises(RiggingError, match="Unsupported image array shape"):
            extractor.extract(np.zeros((10, 10, 5), dtype=np.uint8))

    def test_extract_invalid_type_raises_rigging_error(self):
        extractor = ContourExtractor()
        with pytest.raises(RiggingError, match="Unsupported image type"):
            extractor.extract(12345)

    def test_extract_invalid_path_raises_rigging_error(self):
        extractor = ContourExtractor()
        with pytest.raises(RiggingError, match="Image file does not exist"):
            extractor.extract("non_existent_file.png")


class TestDelaunayMeshGenerator:
    """Tests for constrained Delaunay triangulation over character silhouettes."""

    def test_mesh_generator_alias(self):
        assert MeshGenerator is DelaunayMeshGenerator

    def test_generate_mesh_on_synthetic_rectangle(self, synthetic_rect_image):
        extractor = ContourExtractor()
        polygon, bbox = extractor.extract(synthetic_rect_image)
        mask = synthetic_rect_image[:, :, 3]

        generator = DelaunayMeshGenerator(grid_step=20)
        vertices, triangles = generator.generate_mesh(polygon, mask)

        assert isinstance(vertices, np.ndarray)
        assert isinstance(triangles, np.ndarray)
        assert vertices.ndim == 2 and vertices.shape[1] == 2
        assert triangles.ndim == 2 and triangles.shape[1] == 3
        assert len(vertices) >= 4
        assert len(triangles) >= 2

        # Verify all triangle indices reference valid vertices
        assert np.all(triangles >= 0)
        assert np.all(triangles < len(vertices))

    def test_generate_mesh_filters_external_triangles_on_concave_u_shape(self, synthetic_u_shape_image):
        extractor = ContourExtractor()
        polygon, bbox = extractor.extract(synthetic_u_shape_image)
        mask = synthetic_u_shape_image[:, :, 3]

        generator = DelaunayMeshGenerator(grid_step=15)
        vertices, triangles = generator.generate_mesh(polygon, mask)

        # For all triangles, their centroids must be inside the U-shape silhouette
        for tri in triangles:
            v_tri = vertices[tri]
            centroid = np.mean(v_tri, axis=0)
            cx, cy = int(round(centroid[0])), int(round(centroid[1]))
            # Center of the U shape (x: 80..120, y: 40..100) must NOT have triangles
            assert mask[cy, cx] > 0, f"Triangle centroid ({cx}, {cy}) is outside silhouette mask!"

    def test_generate_mesh_with_keypoints_includes_keypoint_locations(self, synthetic_rect_image):
        extractor = ContourExtractor()
        polygon, bbox = extractor.extract(synthetic_rect_image)
        mask = synthetic_rect_image[:, :, 3]

        kp1 = Keypoint(name="chest", x=100.0, y=80.0)
        kp2 = Keypoint(name="pelvis", x=100.0, y=120.0)
        keypoints = {"chest": kp1, "pelvis": kp2}

        generator = DelaunayMeshGenerator(grid_step=25)
        vertices, triangles = generator.generate_mesh(polygon, mask, keypoints=keypoints)

        # Check that keypoint coordinates are present in the mesh vertices
        distances_kp1 = np.linalg.norm(vertices - np.array([100.0, 80.0]), axis=1)
        distances_kp2 = np.linalg.norm(vertices - np.array([100.0, 120.0]), axis=1)
        assert np.min(distances_kp1) < 1.0
        assert np.min(distances_kp2) < 1.0

    def test_generate_mesh_on_fox_benchmark(self, fox_image_path):
        img = Image.open(fox_image_path)
        img_np = np.array(img)
        extractor = ContourExtractor(epsilon_factor=0.005)
        polygon, bbox = extractor.extract(img_np)
        mask = img_np[:, :, 3]

        generator = DelaunayMeshGenerator(grid_step=25)
        vertices, triangles = generator.generate_mesh(polygon, mask)

        assert len(vertices) > 20
        assert len(triangles) > 20
        assert vertices.dtype == np.float32
        assert triangles.dtype == np.int32

    def test_generate_mesh_too_few_contour_points_raises_rigging_error(self):
        generator = DelaunayMeshGenerator()
        mask = np.ones((50, 50), dtype=np.uint8) * 255
        with pytest.raises(RiggingError, match="Contour must have at least 3 points"):
            generator.generate_mesh(np.array([[0, 0], [1, 1]], dtype=np.float32), mask)

    def test_generate_mesh_boundary_subsampling(self, synthetic_rect_image):
        extractor = ContourExtractor()
        polygon, bbox = extractor.extract(synthetic_rect_image)
        mask = synthetic_rect_image[:, :, 3]

        gen_dense = DelaunayMeshGenerator(grid_step=30, boundary_subsample_dist=5.0)
        gen_sparse = DelaunayMeshGenerator(grid_step=30, boundary_subsample_dist=50.0)

        v_dense, _ = gen_dense.generate_mesh(polygon, mask)
        v_sparse, _ = gen_sparse.generate_mesh(polygon, mask)

        assert len(v_dense) > len(v_sparse)

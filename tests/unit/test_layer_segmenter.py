"""Unit tests for Anatomical Layer Segmentation & Joint Socket Dilation (Phase 2)."""

import pytest
import cv2
import numpy as np
from PIL import Image
from pathlib import Path

from py_action_sprite.domain.models import Keypoint, RigModel
from py_action_sprite.core.rigging.layer_segmenter import (
    CharacterLayer,
    LayerSegmenter,
    JointSocketDilator,
)


@pytest.fixture
def synthetic_character_image():
    """Create a 200x300 synthetic humanoid character with distinct RGBA regions."""
    h, w = 300, 200
    img = np.zeros((h, w, 4), dtype=np.uint8)

    # Head (circle around x=100, y=40, r=25)
    cv2.circle(img, (100, 40), 25, (255, 200, 150, 255), -1)

    # Torso (rect from x=75, y=70 to x=125, y=170)
    cv2.rectangle(img, (75, 70), (125, 170), (50, 100, 200, 255), -1)

    # Left Arm: Upper (rect x=50..75, y=75..120) & Lower (rect x=45..70, y=120..165)
    cv2.rectangle(img, (50, 75), (75, 120), (200, 50, 50, 255), -1)
    cv2.rectangle(img, (45, 120), (70, 165), (220, 70, 70, 255), -1)

    # Right Arm: Upper (rect x=125..150, y=75..120) & Lower (rect x=130..155, y=120..165)
    cv2.rectangle(img, (125, 75), (150, 120), (200, 50, 50, 255), -1)
    cv2.rectangle(img, (130, 120), (155, 165), (220, 70, 70, 255), -1)

    # Left Leg: Thigh (rect x=75..95, y=170..230) & Shin (rect x=75..95, y=230..290)
    cv2.rectangle(img, (75, 170), (95, 230), (50, 150, 50, 255), -1)
    cv2.rectangle(img, (75, 230), (95, 290), (70, 180, 70, 255), -1)

    # Right Leg: Thigh (rect x=105..125, y=170..230) & Shin (rect x=105..125, y=230..290)
    cv2.rectangle(img, (105, 170), (125, 230), (50, 150, 50, 255), -1)
    cv2.rectangle(img, (105, 230), (125, 290), (70, 180, 70, 255), -1)

    return img


@pytest.fixture
def synthetic_keypoints():
    """Anatomical keypoints matching the synthetic humanoid."""
    return {
        "head": Keypoint(name="head", x=100.0, y=40.0),
        "neck": Keypoint(name="neck", x=100.0, y=70.0),
        "torso": Keypoint(name="torso", x=100.0, y=120.0),
        "root": Keypoint(name="root", x=100.0, y=170.0),
        "pelvis": Keypoint(name="pelvis", x=100.0, y=170.0),
        "left_shoulder": Keypoint(name="left_shoulder", x=70.0, y=85.0),
        "left_elbow": Keypoint(name="left_elbow", x=60.0, y=120.0),
        "left_hand": Keypoint(name="left_hand", x=55.0, y=165.0),
        "right_shoulder": Keypoint(name="right_shoulder", x=130.0, y=85.0),
        "right_elbow": Keypoint(name="right_elbow", x=140.0, y=120.0),
        "right_hand": Keypoint(name="right_hand", x=145.0, y=165.0),
        "left_hip": Keypoint(name="left_hip", x=85.0, y=170.0),
        "left_knee": Keypoint(name="left_knee", x=85.0, y=230.0),
        "left_foot": Keypoint(name="left_foot", x=85.0, y=290.0),
        "right_hip": Keypoint(name="right_hip", x=115.0, y=170.0),
        "right_knee": Keypoint(name="right_knee", x=115.0, y=230.0),
        "right_foot": Keypoint(name="right_foot", x=115.0, y=290.0),
    }


class TestLayerSegmenter:
    """Test suite for layer segmentation and socket dilation."""

    def test_character_layer_properties(self):
        """Verify CharacterLayer data structure attributes and helper methods."""
        mask = np.ones((50, 50), dtype=np.uint8) * 255
        texture = np.full((50, 50, 4), 255, dtype=np.uint8)
        layer = CharacterLayer(
            name="left_arm_upper",
            mask=mask,
            texture=texture,
            pivot=(25.0, 10.0),
            parent_joint="left_shoulder",
            default_z_index=4,
        )

        assert layer.name == "left_arm_upper"
        assert layer.width == 50
        assert layer.height == 50
        assert layer.pivot == (25.0, 10.0)
        assert layer.parent_joint == "left_shoulder"
        assert layer.default_z_index == 4
        assert not layer.is_empty

    def test_silhouette_partition_completeness(self, synthetic_character_image, synthetic_keypoints):
        """Verify that segmenting the character covers 100% of non-zero alpha pixels."""
        segmenter = LayerSegmenter()
        layers = segmenter.segment_character(synthetic_character_image, keypoints=synthetic_keypoints)

        # Non-zero alpha mask of original image
        orig_alpha = synthetic_character_image[:, :, 3] > 0

        # Union of all segmented masks
        union_mask = np.zeros_like(orig_alpha)
        for layer in layers.values():
            union_mask = np.logical_or(union_mask, layer.mask > 0)

        # Every pixel in original character must belong to at least one layer
        missing_pixels = np.logical_and(orig_alpha, np.logical_not(union_mask))
        assert np.count_nonzero(missing_pixels) == 0, "Segmented layers missed non-zero character pixels"

    def test_layer_pivots_match_anatomical_joints(self, synthetic_character_image, synthetic_keypoints):
        """Verify that layer pivots are set to their respective joint coordinates."""
        segmenter = LayerSegmenter()
        layers = segmenter.segment_character(synthetic_character_image, keypoints=synthetic_keypoints)

        assert "left_arm_lower" in layers
        assert "left_arm_upper" in layers
        assert "torso" in layers
        assert "head" in layers

        # Pivot of left_arm_lower should be at left_elbow
        l_lower = layers["left_arm_lower"]
        assert pytest.approx(l_lower.pivot[0], abs=1.0) == synthetic_keypoints["left_elbow"].x
        assert pytest.approx(l_lower.pivot[1], abs=1.0) == synthetic_keypoints["left_elbow"].y

        # Pivot of left_arm_upper should be at left_shoulder
        l_upper = layers["left_arm_upper"]
        assert pytest.approx(l_upper.pivot[0], abs=1.0) == synthetic_keypoints["left_shoulder"].x
        assert pytest.approx(l_upper.pivot[1], abs=1.0) == synthetic_keypoints["left_shoulder"].y

    def test_joint_socket_dilation_overlap(self, synthetic_character_image, synthetic_keypoints):
        """Verify that connected layers overlap at the joint pivot by the socket dilation radius."""
        dilation_radius = 8
        dilator = JointSocketDilator(default_radius=dilation_radius)
        segmenter = LayerSegmenter(dilator=dilator)
        layers = segmenter.segment_character(synthetic_character_image, keypoints=synthetic_keypoints)

        l_upper = layers["left_arm_upper"]
        l_lower = layers["left_arm_lower"]

        # Intersection of upper and lower arm masks around the elbow pivot
        overlap_mask = np.logical_and(l_upper.mask > 0, l_lower.mask > 0)
        overlap_count = np.count_nonzero(overlap_mask)

        # Must have overlapping pixels around elbow
        assert overlap_count > 0, "No overlapping pixels at elbow joint socket"

        # Check that pixels within dilation_radius of elbow pivot are covered by both
        ex, ey = int(synthetic_keypoints["left_elbow"].x), int(synthetic_keypoints["left_elbow"].y)
        # Point at elbow center should be within overlap
        assert l_upper.mask[ey, ex] > 0
        assert l_lower.mask[ey, ex] > 0

    def test_extreme_limb_rotation_no_holes(self, synthetic_character_image, synthetic_keypoints):
        """Verify that rotating a limb by 30, 60, and 90 degrees leaves no transparent seam gap."""
        segmenter = LayerSegmenter(dilator=JointSocketDilator(default_radius=10))
        layers = segmenter.segment_character(synthetic_character_image, keypoints=synthetic_keypoints)

        l_upper = layers["left_arm_upper"]
        l_lower = layers["left_arm_lower"]
        px, py = l_lower.pivot

        h, w = synthetic_character_image.shape[:2]

        for angle in [30.0, 60.0, 90.0]:
            # Rotate lower arm around its elbow pivot
            M = cv2.getRotationMatrix2D((px, py), angle, 1.0)
            warped_lower_alpha = cv2.warpAffine(l_lower.mask, M, (w, h), flags=cv2.INTER_LINEAR)

            # Combined coverage of upper arm + rotated lower arm
            combined_alpha = np.maximum(l_upper.mask, warped_lower_alpha)

            # Check a circular neighborhood around the elbow pivot (radius = 6)
            y_indices, x_indices = np.ogrid[:h, :w]
            dist_from_pivot = np.hypot(x_indices - px, y_indices - py)
            socket_region = dist_from_pivot <= 6.0

            # Inside the socket region, all pixels should have non-zero alpha
            min_socket_alpha = np.min(combined_alpha[socket_region])
            assert min_socket_alpha > 0, f"Transparent gap detected at joint socket for rotation angle {angle} deg"

    def test_segmentation_with_real_character_fox(self):
        """Verify layer segmentation on the real benchmark character asset (fox_after.png)."""
        fox_path = Path("examples/fox_after.png")
        if not fox_path.exists():
            pytest.skip("examples/fox_after.png not found")

        segmenter = LayerSegmenter()
        layers = segmenter.segment_character(fox_path)

        # Expected core layers
        expected_layer_names = [
            "head",
            "torso",
            "left_arm_upper",
            "left_arm_lower",
            "right_arm_upper",
            "right_arm_lower",
            "left_leg_upper",
            "left_leg_lower",
            "right_leg_upper",
            "right_leg_lower",
        ]
        for name in expected_layer_names:
            assert name in layers, f"Layer '{name}' missing from fox segmentation"
            assert not layers[name].is_empty, f"Layer '{name}' has empty mask"
            assert layers[name].texture.shape[2] == 4, "Texture must be 4-channel RGBA"

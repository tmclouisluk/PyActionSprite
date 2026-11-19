"""Rigging, joint detection, Delaunay mesh generation, and skinning for 2D characters."""

from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image

from py_action_sprite.domain.exceptions import RiggingError
from py_action_sprite.domain.models import RigModel
from py_action_sprite.core.rigging.joint_detector import JointDetector, JointEstimator
from py_action_sprite.core.rigging.layer_segmenter import (
    CharacterLayer,
    JointSocketDilator,
    LayerSegmenter,
)
from py_action_sprite.core.rigging.mesh_generator import (
    ContourExtractor,
    DelaunayMeshGenerator,
    MeshGenerator,
)
from py_action_sprite.core.rigging.skinning import SkinningEngine, SkinningWeights


def build_rig(
    image: Union[np.ndarray, Image.Image, Path, str],
    grid_step: int = 25,
    epsilon_factor: float = 0.005,
    falloff_power: float = 2.0,
    max_influences: Optional[int] = 4,
) -> RigModel:
    """Build a complete RigModel containing keypoints, bones, Delaunay mesh, and skinning weights.

    Args:
        image: RGBA numpy array, PIL Image, or path to character image.
        grid_step: Spacing between interior mesh vertices.
        epsilon_factor: Douglas-Peucker contour simplification tolerance.
        falloff_power: Distance falloff power for LBS bone weights.
        max_influences: Maximum active bone influences per vertex (sparsification).

    Returns:
        RigModel fully populated with skeletal and mesh data.
    """
    extractor = ContourExtractor(epsilon_factor=epsilon_factor)
    polygon, bbox = extractor.extract(image)
    _, mask = extractor._load_mask(image)

    estimator = JointEstimator()
    keypoints = estimator.estimate_joints(image, contour=polygon, bbox=bbox)
    bones = estimator.build_bones(keypoints)

    mesh_gen = DelaunayMeshGenerator(grid_step=grid_step)
    vertices, triangles = mesh_gen.generate_mesh(polygon, mask, keypoints=keypoints)

    skinning = SkinningWeights(falloff_power=falloff_power, max_influences=max_influences)
    skinning_weights = skinning.compute_weights(vertices, bones, keypoints)

    return RigModel(
        keypoints=keypoints,
        bones=bones,
        vertices=vertices,
        triangles=triangles,
        skinning_weights=skinning_weights,
        root_keypoint="root",
        character_bbox=bbox,
    )


__all__ = [
    "CharacterLayer",
    "ContourExtractor",
    "DelaunayMeshGenerator",
    "JointDetector",
    "JointEstimator",
    "JointSocketDilator",
    "LayerSegmenter",
    "MeshGenerator",
    "SkinningEngine",
    "SkinningWeights",
    "build_rig",
]

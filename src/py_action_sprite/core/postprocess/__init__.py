"""Post-processing engines: PyReBack bridge, ground anchoring, and edge matting."""

from py_action_sprite.core.postprocess.ground_anchor import (
    GroundAnchor,
    StabilizationResult,
    detect_foot_contact,
)
from py_action_sprite.core.postprocess.onion_skin import (
    CYAN_BLUE_MATRIX,
    RED_ORANGE_MATRIX,
    OnionSkinRenderer,
)
from py_action_sprite.core.postprocess.pyreback_bridge import (
    PyReBackBridge,
    refine_frame_edges,
    remove_input_background,
)

__all__ = [
    "PyReBackBridge",
    "remove_input_background",
    "refine_frame_edges",
    "GroundAnchor",
    "StabilizationResult",
    "detect_foot_contact",
    "OnionSkinRenderer",
    "RED_ORANGE_MATRIX",
    "CYAN_BLUE_MATRIX",
]

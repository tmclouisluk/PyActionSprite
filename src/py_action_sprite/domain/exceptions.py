"""Domain exception hierarchy for PyActionSprite."""


class PyActionSpriteError(Exception):
    """Base exception for all errors raised by PyActionSprite."""


class RiggingError(PyActionSpriteError):
    """Raised when character contour extraction, joint detection, mesh generation, or skinning fails."""


class KinematicError(PyActionSpriteError):
    """Raised when kinematic trajectory evaluation or joint angle computation fails."""


class AtlasPackError(PyActionSpriteError):
    """Raised when packing animation frames into a sprite sheet atlas fails."""


class PyReBackBridgeError(PyActionSpriteError):
    """Raised when interacting with the PyReBack background removal or edge matting engine fails."""


class ConfigurationError(PyActionSpriteError):
    """Raised when configuration parameters or validation rules are violated."""


class ManifestError(PyActionSpriteError):
    """Raised when generating, exporting, or validating game engine sprite sheet manifest fails."""


class ComfyUIError(PyActionSpriteError):
    """Raised when communication, upload, queueing, or execution with ComfyUI API fails."""


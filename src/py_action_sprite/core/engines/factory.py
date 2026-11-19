"""Engine factory for dynamically instantiating animation generation engines."""

import inspect
from typing import Any, Callable, Dict, List, Optional, Type, Union

from py_action_sprite.domain.enums import EngineType
from py_action_sprite.core.engines.base import IAnimationEngine
from py_action_sprite.core.engines.animated_drawings import AnimatedDrawingsEngine
from py_action_sprite.core.engines.comfyui.engine import ComfyUIEngine
from py_action_sprite.core.engines.neural_tps import NeuralWarpingEngine
from py_action_sprite.core.engines.procedural import ProceduralMeshEngine


class EngineFactory:
    """Factory and registry for animation generation engine backends."""

    _registry: Dict[str, Any] = {
        "animated_drawings": AnimatedDrawingsEngine,
        "neural_tps": NeuralWarpingEngine,
        "procedural": ProceduralMeshEngine,
        "comfyui": ComfyUIEngine,
    }

    @classmethod
    def register_engine(
        cls,
        name: str,
        engine_cls_or_factory: Union[Type[IAnimationEngine], Callable[..., IAnimationEngine]],
    ) -> None:
        """Register a custom engine backend."""
        key = name.strip().lower().replace("-", "_")
        cls._registry[key] = engine_cls_or_factory

    @classmethod
    def list_engines(cls) -> List[str]:
        """Return list of registered engine names."""
        return list(cls._registry.keys())

    @classmethod
    def create_engine(
        cls,
        engine_type: Union[str, EngineType] = EngineType.ANIMATED_DRAWINGS,
        **kwargs: Any,
    ) -> IAnimationEngine:
        """Create and return an engine instance for the specified engine type.

        Args:
            engine_type: EngineType enum or string identifier ('animated_drawings', 'neural_tps', 'procedural').
            **kwargs: Extra arguments forwarded to engine constructor.

        Returns:
            IAnimationEngine instance.

        Raises:
            ValueError: If engine_type is not recognized.
        """
        if isinstance(engine_type, EngineType):
            raw_key = engine_type.value
        else:
            raw_key = str(engine_type)

        key = raw_key.strip().lower().replace("-", "_")

        # Map aliases
        alias_map = {
            "animated": "animated_drawings",
            "animated_drawing": "animated_drawings",
            "animateddrawings": "animated_drawings",
            "tps": "neural_tps",
            "tpsmm": "neural_tps",
            "neural": "neural_tps",
            "mesh": "procedural",
            "comfy": "comfyui",
            "sd": "comfyui",
            "diffusion": "comfyui",
        }
        key = alias_map.get(key, key)

        if key not in cls._registry:
            valid = list(cls._registry.keys())
            raise ValueError(f"Unknown engine type '{engine_type}'. Expected one of {valid}")

        engine_cls = cls._registry[key]
        if isinstance(engine_cls, type):
            sig = inspect.signature(engine_cls.__init__)
            accepts_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if accepts_var_kwargs:
                return engine_cls(**kwargs)
            valid_args = {k: v for k, v in kwargs.items() if k in sig.parameters}
            return engine_cls(**valid_args)
        elif callable(engine_cls):
            return engine_cls(**kwargs)
        raise ValueError(f"Invalid engine registry entry for '{key}': {engine_cls}")

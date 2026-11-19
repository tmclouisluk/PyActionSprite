"""Unit tests for pluggable EngineFactory and EngineType registry (Phase 5)."""

import pytest

from py_action_sprite.domain.enums import EngineType
from py_action_sprite.core.engines.base import IAnimationEngine
from py_action_sprite.core.engines.animated_drawings import AnimatedDrawingsEngine
from py_action_sprite.core.engines.neural_tps import NeuralWarpingEngine
from py_action_sprite.core.engines.procedural import ProceduralMeshEngine
from py_action_sprite.core.engines.factory import EngineFactory


class TestEngineFactory:
    """Test suite for EngineFactory registration, resolution, and instantiation."""

    def test_engine_type_enum(self):
        """Verify EngineType enum members and string conversions."""
        assert EngineType.ANIMATED_DRAWINGS == "animated_drawings"
        assert EngineType.NEURAL_TPS == "neural_tps"
        assert EngineType.PROCEDURAL == "procedural"

        assert EngineType.from_str("animated_drawings") == EngineType.ANIMATED_DRAWINGS
        assert EngineType.from_str("NEURAL_TPS") == EngineType.NEURAL_TPS
        assert EngineType.from_str("procedural") == EngineType.PROCEDURAL

    def test_create_engine_animated_drawings(self):
        """Verify factory creates AnimatedDrawingsEngine."""
        engine = EngineFactory.create_engine("animated_drawings")
        assert isinstance(engine, AnimatedDrawingsEngine)
        assert engine.name == "animated_drawings"

        # Also via Enum
        engine_enum = EngineFactory.create_engine(EngineType.ANIMATED_DRAWINGS)
        assert isinstance(engine_enum, AnimatedDrawingsEngine)

    def test_create_engine_neural_tps(self):
        """Verify factory creates NeuralWarpingEngine."""
        engine = EngineFactory.create_engine("neural_tps")
        assert isinstance(engine, NeuralWarpingEngine)
        assert engine.name == "neural_tps"

    def test_create_engine_procedural(self):
        """Verify factory creates ProceduralMeshEngine."""
        engine = EngineFactory.create_engine("procedural")
        assert isinstance(engine, ProceduralMeshEngine)
        assert engine.name == "procedural"

    def test_create_engine_case_insensitive(self):
        """Verify case-insensitive string resolution."""
        e1 = EngineFactory.create_engine("Animated_Drawings")
        assert isinstance(e1, AnimatedDrawingsEngine)

        e2 = EngineFactory.create_engine("PROCEDURAL")
        assert isinstance(e2, ProceduralMeshEngine)

    def test_create_engine_unknown_raises_value_error(self):
        """Verify unknown engine name raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            EngineFactory.create_engine("non_existent_engine")
        assert "non_existent_engine" in str(exc_info.value)

    def test_custom_engine_registration(self):
        """Verify registering a custom third-party engine."""
        class DummyCustomEngine(IAnimationEngine):
            name = "custom_test"
            def deform_mesh(self, rig, pose): return None
            def render_frame(self, image, rig, pose, **kwargs): return None
            def render_animation(self, image, action, **kwargs): return []

        EngineFactory.register_engine("custom_test", DummyCustomEngine)
        created = EngineFactory.create_engine("custom_test")
        assert isinstance(created, DummyCustomEngine)
        assert created.name == "custom_test"

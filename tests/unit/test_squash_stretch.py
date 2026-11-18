"""Unit tests for SquashStretchEngine secondary animation physics (Feature 6.2)."""

import pytest
import numpy as np

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.exceptions import KinematicError
from py_action_sprite.domain.models import PoseTransform, SquashStretchConfig
from py_action_sprite.core.actions.squash_stretch import SquashStretchEngine


class TestSquashStretchEngine:
    """Tests for volume-preserving squash and stretch physics engine."""

    def test_default_initialization(self):
        engine = SquashStretchEngine()
        assert engine.config is not None
        assert engine.config.enabled is True
        assert engine.config.volume_preservation is True

    def test_custom_config_initialization(self):
        config = SquashStretchConfig(
            enabled=True,
            amplitude=0.25,
            volume_preservation=True,
            max_stretch=1.8,
            min_squash=0.4,
        )
        engine = SquashStretchEngine(config=config)
        assert engine.config.amplitude == 0.25
        assert engine.config.max_stretch == 1.8

    def test_disabled_engine_returns_neutral_scale(self):
        config = SquashStretchConfig(enabled=False)
        engine = SquashStretchEngine(config=config)

        for phase in [0.0, 0.1, 0.25, 0.5, 0.75, 0.85, 1.0]:
            sx, sy = engine.compute_scale(ActionType.JUMP, phase)
            assert sx == 1.0
            assert sy == 1.0

            sx_run, sy_run = engine.compute_scale(ActionType.RUN, phase)
            assert sx_run == 1.0
            assert sy_run == 1.0

    @pytest.mark.parametrize("action", [
        ActionType.RUN,
        ActionType.JUMP,
        ActionType.WALK,
        ActionType.IDLE,
        ActionType.ATTACK,
    ])
    def test_volume_preservation_across_all_actions(self, action):
        """Volume preservation constraint sx * sy ~= 1.0 must hold across phase [0, 1]."""
        engine = SquashStretchEngine()
        phases = np.linspace(0.0, 1.0, 50)

        for phase in phases:
            sx, sy = engine.compute_scale(action, float(phase))
            assert sx > 0.0, f"sx must be positive, got {sx} at phase {phase}"
            assert sy > 0.0, f"sy must be positive, got {sy} at phase {phase}"
            volume = sx * sy
            assert pytest.approx(volume, abs=1e-3) == 1.0, (
                f"Volume constraint sx * sy = 1.0 violated for {action} at phase {phase}: "
                f"sx={sx}, sy={sy}, product={volume}"
            )

    def test_jump_trajectory_milestones(self):
        """Feature 6.2 explicit milestones for jump action:
        - Anticipation (0 <= t < 0.2): sy = 0.88, sx = 1.14 (crouch compression)
        - Launch (0.2 <= t < 0.5): sy = 1.15, sx = 0.87 (vertical stretch)
        - Apex (0.5 <= t < 0.75): sy = 1.02, sx = 0.98 (neutral float)
        - Landing (0.75 <= t <= 1.0): sy = 0.82-0.85, sx = 1.18-1.22 (impact cushion)
        """
        engine = SquashStretchEngine()

        # Anticipation crouch around t = 0.1
        sx_crouch, sy_crouch = engine.compute_scale(ActionType.JUMP, 0.10)
        assert sy_crouch < 1.0, f"Anticipation should be squash (sy < 1.0), got sy={sy_crouch}"
        assert sx_crouch > 1.0, f"Anticipation should widen (sx > 1.0), got sx={sx_crouch}"
        assert pytest.approx(sy_crouch, abs=0.04) == 0.88
        assert pytest.approx(sx_crouch, abs=0.04) == 1.14

        # Launch takeoff stretch around t = 0.35
        sx_launch, sy_launch = engine.compute_scale(ActionType.JUMP, 0.35)
        assert sy_launch > 1.0, f"Launch should be stretch (sy > 1.0), got sy={sy_launch}"
        assert sx_launch < 1.0, f"Launch should narrow (sx < 1.0), got sx={sx_launch}"
        assert pytest.approx(sy_launch, abs=0.04) == 1.15
        assert pytest.approx(sx_launch, abs=0.04) == 0.87

        # Apex float around t = 0.60
        sx_apex, sy_apex = engine.compute_scale(ActionType.JUMP, 0.60)
        assert pytest.approx(sy_apex, abs=0.05) == 1.02
        assert pytest.approx(sx_apex, abs=0.05) == 0.98

        # Landing impact cushion around t = 0.85
        sx_land, sy_land = engine.compute_scale(ActionType.JUMP, 0.85)
        assert sy_land < 1.0, f"Landing impact should squash (sy < 1.0), got sy={sy_land}"
        assert sx_land > 1.0, f"Landing impact should widen (sx > 1.0), got sx={sx_land}"
        assert 0.78 <= sy_land <= 0.88
        assert 1.14 <= sx_land <= 1.28

    def test_run_stride_foot_strike_compression(self):
        """Feature 6.2: Run action should produce subtle 4% periodic vertical compression."""
        engine = SquashStretchEngine()
        phases = np.linspace(0.0, 1.0, 64)
        sy_values = [engine.compute_scale(ActionType.RUN, float(p))[1] for p in phases]

        min_sy = min(sy_values)
        max_sy = max(sy_values)

        # 4% compression means min_sy ~= 0.96
        assert pytest.approx(min_sy, abs=0.02) == 0.96
        # Max scale should not exceed 1.02
        assert max_sy <= 1.03

        # Foot strike compression occurs twice per stride cycle
        # Check that there are at least two local minima
        local_minima = 0
        for i in range(1, len(sy_values) - 1):
            if sy_values[i] < sy_values[i - 1] and sy_values[i] < sy_values[i + 1]:
                if sy_values[i] < 0.98:
                    local_minima += 1
        assert local_minima >= 2, f"Expected at least 2 foot-strike compressions, got {local_minima}"

    def test_apply_to_pose_transform(self):
        engine = SquashStretchEngine()
        pose = PoseTransform(
            phase=0.35,
            joint_rotations={"left_hip": 20.0, "right_hip": -20.0},
            root_offset=(0.0, -10.0),
            scale=(1.0, 1.0),
        )

        deformed_pose = engine.apply(pose, ActionType.JUMP)

        assert deformed_pose.phase == 0.35
        assert deformed_pose.joint_rotations == pose.joint_rotations
        assert deformed_pose.root_offset == pose.root_offset
        assert deformed_pose.scale != (1.0, 1.0)
        sx, sy = deformed_pose.scale
        assert pytest.approx(sx * sy, abs=1e-3) == 1.0
        assert sy > 1.0  # Launch stretch

    def test_string_action_name_support(self):
        engine = SquashStretchEngine()
        sx1, sy1 = engine.compute_scale("jump", 0.35)
        sx2, sy2 = engine.compute_scale(ActionType.JUMP, 0.35)
        assert sx1 == sx2
        assert sy1 == sy2

    def test_scale_clamping_to_min_and_max(self):
        config = SquashStretchConfig(
            min_squash=0.90,
            max_stretch=1.05,
        )
        engine = SquashStretchEngine(config=config)
        sx, sy = engine.compute_scale(ActionType.JUMP, 0.85)
        assert sy >= 0.90
        sx_launch, sy_launch = engine.compute_scale(ActionType.JUMP, 0.35)
        assert sy_launch <= 1.05

    def test_volume_preservation_disabled(self):
        config = SquashStretchConfig(volume_preservation=False)
        engine = SquashStretchEngine(config=config)
        sx, sy = engine.compute_scale(ActionType.JUMP, 0.35)
        assert sx == 1.0
        assert sy > 1.0

    def test_config_validate_volume(self):
        config = SquashStretchConfig()
        assert config.validate_volume(1.0, 1.0) is True
        assert config.validate_volume(1.25, 0.8) is True
        assert config.validate_volume(1.5, 0.5) is False

    def test_invalid_phase_raises_kinematic_error(self):
        engine = SquashStretchEngine()
        with pytest.raises(KinematicError, match="Phase must be within"):
            engine.compute_scale(ActionType.JUMP, -0.1)
        with pytest.raises(KinematicError, match="Phase must be within"):
            engine.compute_scale(ActionType.JUMP, 1.1)

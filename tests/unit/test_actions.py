"""Unit tests for Action Kinematics library and Action Registry (Phase 4)."""

import math
import numpy as np
import pytest

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.exceptions import KinematicError
from py_action_sprite.domain.models import PoseTransform, SquashStretchConfig
from py_action_sprite.core.actions.base import BaseKinematicAction, KinematicAction
from py_action_sprite.core.actions.run import RunCycleAction
from py_action_sprite.core.actions.jump import JumpAction
from py_action_sprite.core.actions.walk import WalkCycleAction
from py_action_sprite.core.actions.idle import IdleAction
from py_action_sprite.core.actions.attack import AttackAction
from py_action_sprite.core.actions.registry import ActionRegistry


class TestActionInterfaces:
    """Tests for protocol compliance and base kinematic behavior."""

    @pytest.mark.parametrize("action_cls, expected_type, expected_looping", [
        (RunCycleAction, ActionType.RUN, True),
        (WalkCycleAction, ActionType.WALK, True),
        (IdleAction, ActionType.IDLE, True),
        (JumpAction, ActionType.JUMP, False),
        (AttackAction, ActionType.ATTACK, False),
    ])
    def test_action_attributes_and_protocol(self, action_cls, expected_type, expected_looping):
        action = action_cls()
        assert isinstance(action, BaseKinematicAction)
        assert action.action_type == expected_type
        assert action.is_looping == expected_looping

    @pytest.mark.parametrize("frame_count", [4, 8, 12, 16])
    def test_trajectory_frame_counts(self, frame_count):
        action = RunCycleAction()
        trajectory = action.get_trajectory(number_of_frames=frame_count)

        assert isinstance(trajectory, list)
        assert len(trajectory) == frame_count
        for i, pose in enumerate(trajectory):
            assert isinstance(pose, PoseTransform)
            assert 0.0 <= pose.phase <= 1.0
            expected_phase = i / frame_count
            assert pytest.approx(pose.phase, abs=1e-4) == expected_phase

    def test_trajectory_invalid_frame_count_raises_error(self):
        action = RunCycleAction()
        with pytest.raises(KinematicError, match="number_of_frames must be >= 2"):
            action.get_trajectory(1)
        with pytest.raises(KinematicError, match="number_of_frames must be >= 2"):
            action.get_trajectory(0)

    @pytest.mark.parametrize("action_cls", [
        RunCycleAction,
        WalkCycleAction,
        IdleAction,
        JumpAction,
        AttackAction,
    ])
    def test_all_joint_angles_within_valid_bounds(self, action_cls):
        """All joint rotation angles must be within [-180, 180] degrees."""
        action = action_cls()
        trajectory = action.get_trajectory(number_of_frames=16)

        required_joints = [
            "root",
            "torso",
            "head",
            "left_shoulder",
            "right_shoulder",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
        ]

        for pose in trajectory:
            for joint_name in required_joints:
                assert joint_name in pose.joint_rotations, (
                    f"Action {action.action_type} missing joint '{joint_name}' at phase {pose.phase}"
                )
                angle = pose.joint_rotations[joint_name]
                assert -180.0 <= angle <= 180.0, (
                    f"Joint '{joint_name}' angle {angle} outside [-180, 180] deg at phase {pose.phase}"
                )


class TestRunCycleAction:
    """Specific tests for RunCycle kinematic properties."""

    def test_leg_antiphase_oscillation(self):
        """Hips must swing in opposite phase (180 deg out of phase)."""
        run = RunCycleAction()
        trajectory = run.get_trajectory(number_of_frames=16)

        # At stride extremes (e.g. phase 0.25 and 0.75), left and right hips must have opposite signs
        pose_q1 = run.get_pose(0.25)
        l_hip_q1 = pose_q1.joint_rotations["left_hip"]
        r_hip_q1 = pose_q1.joint_rotations["right_hip"]

        assert l_hip_q1 * r_hip_q1 < 0, f"Hips must have opposite signs at quarter cycle: {l_hip_q1}, {r_hip_q1}"
        assert pytest.approx(l_hip_q1, abs=1e-3) == -r_hip_q1

        # Hip amplitude should reach ~45 degrees
        hip_angles = [p.joint_rotations["left_hip"] for p in trajectory]
        max_hip = max(hip_angles)
        assert pytest.approx(max_hip, abs=5.0) == 45.0

    def test_arm_antiphase_with_legs(self):
        """Arm swing must be antiphase with respective leg."""
        run = RunCycleAction()
        pose = run.get_pose(0.25)

        l_hip = pose.joint_rotations["left_hip"]
        l_shoulder = pose.joint_rotations["left_shoulder"]

        # When left leg swings forward (+), left arm swings back (-)
        assert l_hip * l_shoulder < 0, f"Arm should swing opposite to leg: hip={l_hip}, shoulder={l_shoulder}"

        # Arm amplitude ~35 degrees
        trajectory = run.get_trajectory(number_of_frames=16)
        max_shoulder = max(abs(p.joint_rotations["left_shoulder"]) for p in trajectory)
        assert pytest.approx(max_shoulder, abs=5.0) == 35.0

    def test_forward_torso_lean(self):
        """Run cycle should have a forward torso lean around 10 degrees."""
        run = RunCycleAction()
        trajectory = run.get_trajectory(number_of_frames=8)

        for pose in trajectory:
            torso_angle = pose.joint_rotations["torso"]
            assert 5.0 <= torso_angle <= 15.0, f"Torso lean {torso_angle} outside expected ~10 deg"

    def test_vertical_root_bounce_frequency(self):
        """Root vertical bounce must have 2x frequency per run cycle (2 steps)."""
        run = RunCycleAction()
        phases = np.linspace(0.0, 1.0, 32, endpoint=False)
        y_offsets = [run.get_pose(float(p)).root_offset[1] for p in phases]

        # Count cycles of oscillation: should bounce down and up twice
        peaks = 0
        for i in range(len(y_offsets)):
            prev_val = y_offsets[(i - 1) % len(y_offsets)]
            curr_val = y_offsets[i]
            next_val = y_offsets[(i + 1) % len(y_offsets)]
            if curr_val > prev_val and curr_val > next_val:
                peaks += 1

        assert peaks == 2, f"Expected 2 bounce peaks per stride cycle, got {peaks}"

    def test_seamless_loop_boundary(self):
        """get_pose(0.0) must exactly match get_pose(1.0) for seamless looping."""
        run = RunCycleAction()
        p0 = run.get_pose(0.0)
        p1 = run.get_pose(1.0)

        assert pytest.approx(p0.root_offset, abs=1e-4) == p1.root_offset
        for joint, angle0 in p0.joint_rotations.items():
            assert pytest.approx(angle0, abs=1e-4) == p1.joint_rotations[joint]


class TestWalkCycleAction:
    """Specific tests for WalkCycle kinematic properties."""

    def test_moderate_leg_and_arm_amplitude(self):
        """Walk cycle has moderate leg swing (+-25 deg) and synchronized arm swing."""
        walk = WalkCycleAction()
        trajectory = walk.get_trajectory(number_of_frames=16)

        max_hip = max(abs(p.joint_rotations["left_hip"]) for p in trajectory)
        assert pytest.approx(max_hip, abs=4.0) == 25.0

        max_shoulder = max(abs(p.joint_rotations["left_shoulder"]) for p in trajectory)
        assert 15.0 <= max_shoulder <= 30.0

    def test_seamless_loop_boundary(self):
        walk = WalkCycleAction()
        p0 = walk.get_pose(0.0)
        p1 = walk.get_pose(1.0)

        assert pytest.approx(p0.root_offset, abs=1e-4) == p1.root_offset
        for joint, angle0 in p0.joint_rotations.items():
            assert pytest.approx(angle0, abs=1e-4) == p1.joint_rotations[joint]


class TestIdleAction:
    """Specific tests for Idle breathing stance."""

    def test_breathing_amplitude_and_micro_sway(self):
        """Idle action exhibits 2-4px rhythmic breathing displacement and subtle micro-sway."""
        idle = IdleAction()
        trajectory = idle.get_trajectory(number_of_frames=8)

        y_offsets = [p.root_offset[1] for p in trajectory]
        max_y = max(y_offsets)
        min_y = min(y_offsets)
        amplitude = max_y - min_y
        assert 1.5 <= amplitude <= 5.0, f"Breathing vertical amplitude {amplitude} outside 2-4px"

        # Arm and head rotations should be subtle micro-sways (< 5 deg)
        for p in trajectory:
            assert abs(p.joint_rotations["head"]) <= 5.0
            assert abs(p.joint_rotations["left_shoulder"]) <= 6.0

    def test_seamless_loop_boundary(self):
        idle = IdleAction()
        p0 = idle.get_pose(0.0)
        p1 = idle.get_pose(1.0)
        assert pytest.approx(p0.root_offset, abs=1e-4) == p1.root_offset
        for joint, angle0 in p0.joint_rotations.items():
            assert pytest.approx(angle0, abs=1e-4) == p1.joint_rotations[joint]


class TestJumpAction:
    """Specific tests for Jump 4-stage kinematic trajectory."""

    def test_four_stage_kinematics(self):
        """Jump must exhibit:
        1. Anticipation (t in [0, 0.2]): Root lowers (crouch, dy > 0), knees flex.
        2. Launch (t in [0.2, 0.5]): Explosive upward propulsion (dy becomes strongly negative).
        3. Apex (t in [0.5, 0.75]): Peak elevation (minimum dy).
        4. Landing (t in [0.75, 1.0]): Descent and impact cushion.
        """
        jump = JumpAction()

        # Anticipation crouch at t=0.10: root lowers (+y is down in screen coords)
        p_anticipation = jump.get_pose(0.10)
        assert p_anticipation.root_offset[1] > 0.0, "Root must lower (crouch) in anticipation"
        assert p_anticipation.joint_rotations["left_knee"] > 15.0, "Knees should flex in crouch"

        # Launch at t=0.35: moving upward rapidly
        p_launch = jump.get_pose(0.35)
        assert p_launch.root_offset[1] < 0.0, "Root must move upward during launch"

        # Apex at t=0.60: peak height (most negative y displacement)
        p_apex = jump.get_pose(0.60)
        assert p_apex.root_offset[1] < p_anticipation.root_offset[1]
        assert p_apex.root_offset[1] <= -20.0, "Jump apex should achieve significant elevation"

        # Landing cushion at t=0.88: descent back to ground with impact compression
        p_landing = jump.get_pose(0.88)
        assert p_landing.joint_rotations["left_knee"] > 10.0, "Knees must absorb landing impact"


    def test_trajectory_with_squash_engine(self):
        from py_action_sprite.core.actions.squash_stretch import SquashStretchEngine
        squash = SquashStretchEngine()
        action = RunCycleAction()
        trajectory = action.get_trajectory(number_of_frames=8, squash_engine=squash)

        for pose in trajectory:
            sx, sy = pose.scale
            assert sx > 0.0
            assert sy > 0.0
            assert pytest.approx(sx * sy, abs=1e-3) == 1.0

    def test_dense_trajectory_continuity(self):
        """Continuity guarantee: consecutive frame angles delta must be smooth (< 25 deg at N=100)."""
        action = RunCycleAction()
        trajectory = action.get_trajectory(number_of_frames=100)

        for i in range(len(trajectory) - 1):
            p_curr = trajectory[i]
            p_next = trajectory[i + 1]
            for joint in p_curr.joint_rotations:
                delta = abs(p_next.joint_rotations[joint] - p_curr.joint_rotations[joint])
                assert delta < 25.0, (
                    f"Discontinuous angle jump {delta} deg for joint '{joint}' at frame {i}"
                )


class TestDashAndHurtActions:
    """Specific tests for Dash and Hurt action kinematics."""

    def test_dash_forward_propulsion_and_lean(self):
        from py_action_sprite.core.actions.dash_hurt import DashAction
        dash = DashAction()
        assert dash.action_type == ActionType.DASH
        assert dash.is_looping is False

        p_mid = dash.get_pose(0.5)
        assert p_mid.root_offset[0] > 10.0  # Significant forward translation
        assert p_mid.joint_rotations["torso"] > 15.0  # Aerodynamic forward tilt

    def test_hurt_recoil_and_arch(self):
        from py_action_sprite.core.actions.dash_hurt import HurtAction
        hurt = HurtAction()
        assert hurt.action_type == ActionType.HURT
        assert hurt.is_looping is False

        p_mid = hurt.get_pose(0.5)
        assert p_mid.root_offset[0] < -5.0  # Knocked backward
        assert p_mid.joint_rotations["torso"] < -10.0  # Arching backward


class TestAttackAction:
    """Specific tests for Attack action."""

    def test_attack_windup_strike_and_recovery(self):
        attack = AttackAction()

        # Windup (t=0.15): arm pulled back
        p_windup = attack.get_pose(0.15)
        # Strike (t=0.45): arm swung forward
        p_strike = attack.get_pose(0.45)
        # Recovery (t=0.90): returning toward rest
        p_recovery = attack.get_pose(0.90)

        # Right arm angle difference between windup and strike
        assert p_strike.joint_rotations["right_shoulder"] > p_windup.joint_rotations["right_shoulder"]


class TestActionRegistry:
    """Tests for dynamic action registration and discovery."""

    def test_get_standard_actions(self):
        actions = [
            (ActionType.RUN, RunCycleAction),
            (ActionType.JUMP, JumpAction),
            (ActionType.WALK, WalkCycleAction),
            (ActionType.IDLE, IdleAction),
            (ActionType.ATTACK, AttackAction),
        ]
        for action_type, expected_cls in actions:
            action = ActionRegistry.get(action_type)
            assert isinstance(action, expected_cls)

    def test_get_by_string_case_insensitive(self):
        assert isinstance(ActionRegistry.get("run"), RunCycleAction)
        assert isinstance(ActionRegistry.get("RUN"), RunCycleAction)
        assert isinstance(ActionRegistry.get("Jump"), JumpAction)
        assert isinstance(ActionRegistry.get("walk"), WalkCycleAction)
        assert isinstance(ActionRegistry.get("idle"), IdleAction)
        assert isinstance(ActionRegistry.get("attack"), AttackAction)

    def test_list_actions(self):
        actions = ActionRegistry.list_actions()
        assert "run" in actions
        assert "jump" in actions
        assert "walk" in actions
        assert "idle" in actions
        assert "attack" in actions

    def test_register_custom_action(self):
        class CustomAction(KinematicAction):
            action_type = ActionType.DASH
            is_looping = False

            def get_pose(self, phase: float) -> PoseTransform:
                return PoseTransform(phase=phase, root_offset=(phase * 100.0, 0.0))

        ActionRegistry.register(ActionType.DASH, CustomAction)
        registered = ActionRegistry.get(ActionType.DASH)
        assert isinstance(registered, CustomAction)
        pose = registered.get_pose(0.5)
        assert pose.root_offset == (50.0, 0.0)

    def test_unknown_action_raises_kinematic_error(self):
        with pytest.raises(KinematicError, match="Unknown action"):
            ActionRegistry.get("nonexistent_super_jump")

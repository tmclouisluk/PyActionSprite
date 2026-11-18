"""Dynamic Action Registry for kinematic character actions."""

from typing import Dict, List, Type, Union

from py_action_sprite.domain.enums import ActionType
from py_action_sprite.domain.exceptions import KinematicError
from py_action_sprite.core.actions.base import BaseKinematicAction
from py_action_sprite.core.actions.run import RunCycleAction
from py_action_sprite.core.actions.jump import JumpAction
from py_action_sprite.core.actions.walk import WalkCycleAction
from py_action_sprite.core.actions.idle import IdleAction
from py_action_sprite.core.actions.attack import AttackAction
from py_action_sprite.core.actions.dash_hurt import DashAction, HurtAction


class ActionRegistry:
    """Dynamic registry managing available kinematic action generators."""

    _registry: Dict[str, Type[BaseKinematicAction]] = {}

    @classmethod
    def register(
        cls,
        action_type: Union[str, ActionType],
        action_cls: Type[BaseKinematicAction],
    ) -> None:
        """Register a kinematic action class."""
        if isinstance(action_type, ActionType):
            key = action_type.value.lower()
        else:
            key = str(action_type).strip().lower()
        cls._registry[key] = action_cls

    @classmethod
    def get(cls, action: Union[str, ActionType]) -> BaseKinematicAction:
        """Retrieve an instantiated kinematic action by type or name.

        Args:
            action: ActionType enum or string name (case-insensitive).

        Returns:
            An instantiated BaseKinematicAction.

        Raises:
            KinematicError: If the requested action is not registered.
        """
        if isinstance(action, ActionType):
            key = action.value.lower()
        else:
            key = str(action).strip().lower()

        if key not in cls._registry:
            valid = list(cls._registry.keys())
            raise KinematicError(
                f"Unknown action '{action}'. Available registered actions: {valid}"
            )

        action_cls = cls._registry[key]
        return action_cls()

    @classmethod
    def list_actions(cls) -> List[str]:
        """List all currently registered action keys."""
        return sorted(list(cls._registry.keys()))


# Initialize standard built-in actions
ActionRegistry.register(ActionType.RUN, RunCycleAction)
ActionRegistry.register(ActionType.JUMP, JumpAction)
ActionRegistry.register(ActionType.WALK, WalkCycleAction)
ActionRegistry.register(ActionType.IDLE, IdleAction)
ActionRegistry.register(ActionType.ATTACK, AttackAction)
ActionRegistry.register(ActionType.HURT, HurtAction)
ActionRegistry.register(ActionType.DASH, DashAction)

"""
judge.py
What:  PhysicsJudge: gates each placement before motion, watches contact forces during motion.
Core:  evaluate_plan
Shell: start_episode, step_monitor (both change the judge's own per-episode memory)
"""

from collections.abc import Iterable, Mapping, Sequence

from packing.schema import (
    BagState,
    BodyPose,
    BodyVelocity,
    Contact,
    Item,
    Limits,
    MonitorResult,
    Params,
    PlanDecision,
    TargetPose,
)


class PhysicsJudge:
    """Knows nominal limits always, and one episode's true limits after start_episode()."""

    def __init__(self, params: Params) -> None:
        self._params = params

    def evaluate_plan(
        self,
        item: Item,
        target_pose: TargetPose,
        current_bag_state: BagState,
        approach_speed: float,
    ) -> PlanDecision:
        """
        Purpose:    Predicts, before the arm moves, whether a placement would break something.
        Input:      item to place. target_pose in the bag frame. current_bag_state before it.
                    approach_speed in m/s at touchdown.
        Output:     PlanDecision: approved, or a veto with reason, item, value and limit.
        Complexity: O(n^2) time, O(n) memory for n placed items.
        Hazards:    ValueError if approach_speed is not positive. Uses nominal limits only.
        """
        raise NotImplementedError

    def start_episode(self, items: Iterable[Item], true_limits: Mapping[str, Limits]) -> None:
        """
        Purpose:    Clears all windows, timers and faults, and loads the hidden limits.
        Input:      items of the order. true_limits from sample_true_limits(), by item_id.
        Output:     None.
        Complexity: O(n) time, O(n) memory.
        Hazards:    KeyError if an item has no true limits.
        """
        raise NotImplementedError

    def step_monitor(
        self,
        item_contacts: Mapping[str, Sequence[Contact]],
        item_pose: Mapping[str, BodyPose],
        item_vel: Mapping[str, BodyVelocity],
        dt: float,
        bag_pose: BodyPose | None = None,
        bag_vel: BodyVelocity | None = None,
    ) -> MonitorResult:
        """
        Purpose:    Catches a rupture within one step, and warns early so control can yield.
        Input:      All three mappings are keyed by item_id, world frame, one physics step.
                    item_pose lists every item to check; one without contacts may be missing
                    from item_contacts. dt in s.
                    bag_pose is the pose of the bag frame, bag_vel its velocity. Pass both while
                    the bag moves (V3 lift); None means the bag rests at the world origin.
        Output:     MonitorResult with the worst status, all states and the new faults.
        Complexity: O(c + n * w) time, O(n * w) memory; c contacts, w steps in the window.
        Hazards:    RuntimeError before start_episode(). ValueError if dt is not positive.
                    An item with a GRIPPER contact is held, so bounds and rolling are skipped.
        """
        raise NotImplementedError

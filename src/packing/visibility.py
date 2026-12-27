"""
visibility.py
What:  StagingView, the pose source for code that runs beside the simulation. It shows items in the
       staging area and refuses items that were released into the bag or lie anywhere else.
Core:  none
Shell: StagingView.look, look_all (both call read_pose), release (changes the view's own memory)
Scope: covers only code that gets its poses from this view. The PhysicsJudge contact monitor is a
       separate path: the simulator's sensor adapter hands it true poses, also of items in the
       bag, as simulation ground truth. This guard does not cover it. Python cannot stop code
       that reaches into private fields or holds its own simulator handle.
"""

from collections.abc import Callable, Iterable

from packing.schema import Area, StagedItem

HALVES_PER_SIDE = 2


class HiddenItemError(RuntimeError):
    """The item is in the bag or outside the staging area, so nothing may read its pose."""


class StagingView:
    """One episode's view of the staging area. Released items stay hidden; there is no undo."""

    def __init__(
        self, read_pose: Callable[[str], StagedItem], item_ids: Iterable[str], area: Area
    ) -> None:
        """
        Purpose:    Wraps the raw pose source so planner and controller never hold it themselves.
        Input:      read_pose, item_id -> StagedItem in the world frame. item_ids of the order.
                    area, staging area in m, world frame, center_m on the table surface.
        Output:     None. Every item starts as not released.
        Complexity: O(n) time, O(n) memory.
        Hazards:    Make a new view for each episode. The area must not overlap the bag.
        """
        self._read_pose = read_pose
        self._is_staged = dict.fromkeys(item_ids, True)
        self._area = area

    def look(self, item_id: str) -> StagedItem:
        """
        Purpose:    The one pose query, so a position inside the bag can never reach a decision.
        Input:      item_id, str.
        Output:     StagedItem, world frame, centre inside the staging area (edges included).
        Complexity: O(1) time and memory, plus one read_pose call.
        Hazards:    KeyError if the id is unknown. HiddenItemError if released (read_pose is not
                    called), or if the centre is outside the area or NaN (position not told).
        """
        # CONTRACT
        if not self._is_staged[item_id]:
            raise HiddenItemError(f"{item_id} was released and can no longer be seen")
        staged = self._read_pose(item_id)
        x, y, z = staged.position_m
        center_x, center_y, table_z = self._area.center_m
        size_x, size_y, size_z = self._area.size_m
        # NEGATIVE SPACE
        if not (
            abs(x - center_x) * HALVES_PER_SIDE <= size_x
            and abs(y - center_y) * HALVES_PER_SIDE <= size_y
            and table_z <= z <= table_z + size_z
        ):
            raise HiddenItemError(f"{item_id} is not in the staging area")
        return staged

    def look_all(self) -> tuple[StagedItem, ...]:
        """
        Purpose:    Everything still waiting to be packed, for a plan or a re-plan.
        Input:      None.
        Output:     Items not released, in the constructor's order.
        Complexity: O(n) time, O(n) memory, plus one read_pose call per item not released.
        Hazards:    HiddenItemError if any of them is outside the area, for example an item in
                    the gripper before release(). No partial result, so no item is lost silently.
        """
        return tuple(self.look(item_id) for item_id, staged in self._is_staged.items() if staged)

    def release(self, item_id: str) -> None:
        """
        Purpose:    Hides an item for the rest of the episode.
        Input:      item_id, str.
        Output:     None. A repeated call changes nothing.
        Complexity: O(1) time, O(1) memory.
        Hazards:    KeyError if the id is unknown. Call it when the gripper lifts the item out of
                    staging, at the latest when it lets go in the bag.
        """
        # CONTRACT
        if item_id not in self._is_staged:
            raise KeyError(item_id)
        self._is_staged[item_id] = False

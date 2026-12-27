"""
staging.py
What:  Synthetic perception of the staging area: true poses in, noisy poses and labels out.
Core:  observe (all randomness comes from the given generator)
Shell: none
"""

from collections.abc import Iterable, Mapping

import numpy as np

from packing.schema import ItemClass, ItemProfile, StagedItem, StagingParams


def observe(
    staged: Iterable[StagedItem],
    params: StagingParams,
    profiles: Mapping[ItemClass, ItemProfile],
    rng: np.random.Generator,
) -> tuple[StagedItem, ...]:
    """
    Purpose:    Stands in for a real detector, so planners never get perfect input.
    Input:      staged, true items in the world frame. params, noise levels. profiles, used when
                a label is swapped. rng, seeded per episode.
    Output:     Same items and ids, same order, with noisy x, y, z, yaw and maybe a wrong class.
    Complexity: O(n) time, O(n) memory.
    Hazards:    A swapped label also swaps the profile the planner and evaluate_plan() see.
                Keep the true items for the simulator and for step_monitor().
    """
    raise NotImplementedError

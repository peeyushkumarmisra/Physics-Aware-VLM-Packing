"""
staging.py
What:  Synthetic perception of the staging area: true poses in, noisy poses and labels out.
Core:  observe (all randomness comes from the given generator)
Shell: none
"""

from collections.abc import Iterable, Mapping
from dataclasses import replace

import numpy as np

from packing.schema import ItemProfile, StagedItem, StagingParams


def observe(
    staged: Iterable[StagedItem],
    params: StagingParams,
    profiles: Mapping[str, ItemProfile],
    rng: np.random.Generator,
) -> tuple[StagedItem, ...]:
    """
    Purpose:    Stands in for a real detector, so planners never get perfect input.
    Input:      staged, true items in the world frame. params, noise levels. profiles, used when
                a label is swapped. rng, seeded per episode.
    Output:     Same items and ids, same order, with noisy x, y, z, yaw and maybe a wrong class.
                The tilt is passed on without noise.
    Complexity: O(n) time, O(n) memory.
    Hazards:    A swapped label also swaps the profile the planner and evaluate_plan() see.
                Keep the true items for the simulator and for step_monitor().
                Every item uses the same draws, swapped or not, so changing label_noise_prob
                leaves the pose noise of a seed as it was. Needs two or more profiles.
    """
    seen = []
    for true in staged:
        position = rng.normal(true.position_m, params.position_jitter_std_m)
        yaw = rng.normal(true.yaw_rad, params.yaw_jitter_std_rad)
        swapped = rng.random() < params.label_noise_prob
        others = sorted(profiles.keys() - {true.item.profile.cls})
        other = profiles[others[rng.integers(len(others))]]
        item = replace(true.item, profile=other) if swapped else true.item
        seen.append(StagedItem(item, tuple(position.tolist()), yaw, true.tilt_rad))
    return tuple(seen)

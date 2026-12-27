"""
episodes.py
What:  Fixed-seed five-item orders, the same for every benchmark row.
Core:  draw_item_sets, make_episodes
Shell: load_benchmark_params
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import yaml

from packing.schema import (
    Item,
    ItemClass,
    ItemProfile,
    Limits,
    Params,
    StagedItem,
    _block,
    sample_true_limits,
)
from packing.staging import observe


@dataclass(frozen=True)
class BenchmarkParams:
    """
    tunable.benchmark of params.yaml.
    item_sets:   distinct five-item orders; each needs one recorded Gemini plan.
    repeats:     episodes per item set: new layout, jitter and true limits, same items.
    min_gap_m:   free space between neighbours on the staging table.
    max_replans: Gemini re-queries allowed before the arm moves.
    workers:     simulations that run at the same time.
    """

    seed: int
    item_sets: int
    repeats: int
    items_per_order: int
    max_per_class: int
    min_gap_m: float
    max_replans: int
    workers: int


@dataclass(frozen=True)
class Episode:
    """One order to pack. staged and true_limits are hidden from planners."""

    episode_id: str
    item_set: int
    staged: tuple[StagedItem, ...]
    observed: tuple[StagedItem, ...]
    true_limits: Mapping[str, Limits]


def load_benchmark_params(path: str | Path) -> BenchmarkParams:
    """
    Purpose:    Reads the size and seed of the benchmark, so every row runs the same episodes.
    Input:      path to params.yaml.
    Output:     BenchmarkParams, validated.
    Complexity: O(file size) time and memory.
    Hazards:    KeyError or TypeError on missing or unknown keys, ValueError on bad values.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    bench = BenchmarkParams(**_block(raw["tunable"]["benchmark"]))
    # CONTRACT
    counts = (bench.item_sets, bench.repeats, bench.items_per_order, bench.max_per_class)
    if min(*counts, bench.workers) <= 0:
        raise ValueError("benchmark counts must be positive")
    if min(bench.seed, bench.max_replans, bench.min_gap_m) < 0:
        raise ValueError("seed, max_replans and min_gap_m must not be negative")
    if bench.max_per_class * len(ItemClass) < bench.items_per_order:
        raise ValueError("max_per_class is too small to fill an order")
    return bench


def draw_item_sets(
    params: BenchmarkParams, profiles: Mapping[ItemClass, ItemProfile]
) -> tuple[tuple[ItemClass, ...], ...]:
    """
    Purpose:    Picks the orders to pack, each mixing fragile and robust, so order matters.
    Input:      params, BenchmarkParams. profiles, read for their fragile flag.
    Output:     item_sets distinct sorted tuples of items_per_order classes.
    Complexity: O(m) time and memory for m multisets of items_per_order classes.
    Hazards:    ValueError if fewer such sets exist than asked. A larger item_sets keeps the
                earlier sets; a new seed, max_per_class or fragile flag changes them.
    """
    candidates = [
        classes
        for classes in combinations_with_replacement(sorted(ItemClass), params.items_per_order)
        if max(Counter(classes).values()) <= params.max_per_class
        and len({profiles[cls].fragile for cls in classes}) > 1
    ]
    # CONTRACT
    if len(candidates) < params.item_sets:
        raise ValueError(f"only {len(candidates)} item sets exist, asked for {params.item_sets}")
    order = np.random.default_rng(params.seed).permutation(len(candidates))
    return tuple(candidates[i] for i in order[: params.item_sets])


def _lay_out(
    items: Sequence[Item], params: Params, min_gap_m: float, rng: np.random.Generator
) -> tuple[StagedItem, ...]:
    """
    Purpose:    Random true layout of one order, so no planner can rely on fixed positions.
    Input:      items of the order. params, for the staging area and the largest footprint.
                min_gap_m, free space between neighbours in m. rng, seeded per episode.
    Output:     StagedItem per item, same order, world frame, resting on the area surface.
    Complexity: O(n + c) time and memory for n items and c grid cells.
    Hazards:    ValueError if the area has fewer cells than items. Footprints count as round
                (radius = larger half extent): true for every Shape, too small for a box.
    """
    *center, surface_z = params.staging_area.center_m
    *size, _ = params.staging_area.size_m
    largest_radius = max(max(p.half_extents_m[:-1]) for p in params.profiles.values())
    grid = np.floor_divide(size, 2 * largest_radius + min_gap_m).astype(int)
    # CONTRACT
    if len(items) > grid.prod():
        raise ValueError(f"staging area has {grid.prod()} cells for {len(items)} items")
    cell = np.divide(size, grid)
    corner = np.subtract(center, np.divide(size, 2))
    chosen = rng.choice(grid.prod(), size=len(items), replace=False)
    staged = []
    for item, index in zip(items, chosen, strict=True):
        *footprint, half_height = item.profile.half_extents_m
        reach = max(footprint) + min_gap_m / 2
        low = corner + cell * divmod(index, grid[-1]) + reach
        x, y = (low + (cell - 2 * reach) * rng.random(len(grid))).tolist()
        yaw = rng.uniform(-np.pi, np.pi)
        staged.append(StagedItem(item, (x, y, surface_z + half_height), yaw))
    return tuple(staged)


def make_episodes(params: Params, bench: BenchmarkParams) -> tuple[Episode, ...]:
    """
    Purpose:    The fixed episode list every planner is scored on.
    Input:      params, Params. bench, BenchmarkParams.
    Output:     item_sets * repeats episodes, by set, then repeat. First id is set00_rep00.
    Complexity: O(e * n) time and memory for e episodes of n items, plus draw_item_sets.
    Hazards:    ValueError if too few item sets exist or the staging area is too small.
                Each episode has its own generator; sharing one would tie episodes together.
                Ids do not name the class: a planner could read through label noise otherwise.
    """
    episodes = []
    for set_index, classes in enumerate(draw_item_sets(bench, params.profiles)):
        items = [
            Item(f"item_{number:02d}", params.profiles[cls])
            for number, cls in enumerate(classes, start=1)
        ]
        for repeat in range(bench.repeats):
            seed = np.random.SeedSequence(bench.seed, spawn_key=(set_index, repeat))
            rng = np.random.default_rng(seed)
            staged = _lay_out(items, params, bench.min_gap_m, rng)
            true_limits = sample_true_limits(items, params.limit_spread, rng)
            episodes.append(
                Episode(
                    episode_id=f"set{set_index:02d}_rep{repeat:02d}",
                    item_set=set_index,
                    staged=staged,
                    observed=observe(staged, params.staging, params.profiles, rng),
                    true_limits=true_limits,
                )
            )
    return tuple(episodes)

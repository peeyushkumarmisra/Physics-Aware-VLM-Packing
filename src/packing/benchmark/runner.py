"""
runner.py
What:  Runs every benchmark system on the same episodes and collects one score row per system.
Core:  choose_systems
Shell: plans_recorded, run_system
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from packing.benchmark.closed_loop import LiftingExecutor, pack_order
from packing.benchmark.episodes import BenchmarkParams, Episode
from packing.benchmark.scoreboard import ScoreRow, score
from packing.benchmark.standin import StandInExecutor
from packing.judge import PhysicsJudge
from packing.planners.base import Planner, PlannerError
from packing.planners.binary_fragile import BinaryFragilePlanner
from packing.planners.gemini import GeminiPlanner
from packing.planners.rule_based import RuleBasedPlanner
from packing.schema import Params

# (params, episode, judge with the true limits, policy file or None) -> executor
ExecutorFactory = Callable[[Params, Episode, PhysicsJudge, Path | None], LiftingExecutor]


@dataclass(frozen=True)
class System:
    """One row of the scoreboard."""

    name: str
    planner: Planner
    # True puts PhysicsJudge.evaluate_plan() in front of every motion
    gated: bool
    # True lets the planner answer to vetoes before the arm moves
    replans: bool = False
    # trained grasp policy; None is the scripted grasp
    policy: Path | None = None


def make_standin(
    params: Params, episode: Episode, judge: PhysicsJudge, policy: Path | None
) -> LiftingExecutor:
    """
    Purpose:    Executor factory for plumbing tests without a simulator.
    Input:      params. episode. judge and policy, both ignored.
    Output:     StandInExecutor.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Its outcomes are made up; the scoreboard must carry the stand-in note.
    """
    return StandInExecutor(params, episode.true_limits)


def make_sim(
    params: Params, episode: Episode, judge: PhysicsJudge, policy: Path | None
) -> LiftingExecutor:
    """
    Purpose:    Executor factory for real results in MuJoCo (V2 to V4).
    Input:      params. episode, whose true poses fill the scene. judge, already started.
                policy, trained grasp policy or None for the scripted grasp.
    Output:     Executor of packing.sim.executor.
    Complexity: Builds one MuJoCo scene.
    Hazards:    A policy needs PyTorch in the image. The late import keeps the stand-in run and the
                other tests free of MuJoCo.
    """
    from packing.sim.executor import make_executor

    return make_executor(params, episode.staged, judge, policy, visuals=False)


def plans_recorded(
    planner: GeminiPlanner, episodes: Sequence[Episode], params: Params, bench: BenchmarkParams
) -> bool:
    """
    Purpose:    Decides if the Gemini rows may be shown, so no made-up plan passes as Gemini's.
    Input:      planner without a client. episodes. params. bench.
    Output:     True if every plan and re-plan that the episodes need is a real Gemini answer.
    Complexity: One dry run per item set.
    Hazards:    A hand-written plan in the cache counts as not recorded.
    """
    judge = PhysicsJudge(params)
    first_of_set = {e.item_set: e for e in reversed(episodes)}.values()
    try:
        names = {
            pack_order(e.observed, planner, params, judge, max_replans=bench.max_replans).planner
            for e in first_of_set
        }
    except PlannerError:
        return False
    return names == {GeminiPlanner.name}


def choose_systems(gemini: Planner, label: str, policy: Path | None) -> tuple[System, ...]:
    """
    Purpose:    The fixed list of rows: each baseline with and without the gate, so the table
                shows what the planner adds and what PhysicsJudge adds.
    Input:      gemini, the planner of the Gemini rows. label, its name in the table.
                policy, trained grasp policy, or None to leave that row out.
    Output:     Systems in table order.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Pass a label that says so if gemini is a placeholder.
    """
    judged = f"{label} + PhysicsJudge"
    systems = (
        System("Rule-Based", RuleBasedPlanner(), gated=False),
        System("Binary-Fragile", BinaryFragilePlanner(), gated=False),
        System("Rule-Based + PhysicsJudge", RuleBasedPlanner(), gated=True),
        System(label, gemini, gated=False),
        System(judged, gemini, gated=True, replans=True),
    )
    if policy is None:
        return systems
    return (*systems, System(f"{judged} (RL)", gemini, gated=True, replans=True, policy=policy))


def run_system(
    system: System,
    episodes: Sequence[Episode],
    params: Params,
    bench: BenchmarkParams,
    make_executor: ExecutorFactory,
) -> ScoreRow:
    """
    Purpose:    Packs all episodes with one system, under the same conditions as every other.
    Input:      system. episodes. params. bench. make_executor, a fresh executor per episode.
    Output:     ScoreRow.
    Complexity: One full episode each; minutes per episode in simulation.
    Hazards:    The judge always watches the forces, also in rows without the gate, because it
                is the measuring instrument. gated only decides if it may veto beforehand.
    """
    results = []
    for episode in episodes:
        judge = PhysicsJudge(params)
        judge.start_episode([s.item for s in episode.staged], episode.true_limits)
        results.append(
            pack_order(
                episode.observed,
                system.planner,
                params,
                judge if system.gated else None,
                make_executor(params, episode, judge, system.policy),
                max_replans=bench.max_replans if system.replans else 0,
            )
        )
    return score(system.name, results)

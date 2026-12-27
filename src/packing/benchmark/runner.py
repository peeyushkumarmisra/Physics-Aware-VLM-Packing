"""
runner.py
What:  Runs every benchmark system on the same episodes and collects one score row per system.
Core:  choose_systems, _story
Shell: plans_recorded, play, run_systems (simulated episodes run in parallel processes)
Note:  an ExecutorFactory takes params, the episode, the judge with the true limits and a policy
       file or None, and returns the executor for that episode.
"""

import multiprocessing
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import batched, product
from pathlib import Path

from packing.benchmark.closed_loop import LiftingExecutor, pack_order
from packing.benchmark.episodes import BenchmarkParams, Episode
from packing.benchmark.scoreboard import ScoreRow, incomplete_causes, score
from packing.benchmark.standin import StandInExecutor
from packing.judge import PhysicsJudge
from packing.planners.base import Planner, PlannerError
from packing.planners.binary_fragile import BinaryFragilePlanner
from packing.planners.gemini import GeminiPlanner
from packing.planners.rule_based import RuleBasedPlanner
from packing.schema import EpisodeResult, Params

ExecutorFactory = Callable[[Params, Episode, PhysicsJudge, Path | None], LiftingExecutor]


@dataclass(frozen=True)
class System:
    """
    One row of the scoreboard.
    gated:   True puts PhysicsJudge.evaluate_plan() in front of every motion.
    replans: True lets the planner answer to vetoes before the arm moves.
    policy:  trained grasp policy; None is the scripted grasp.
    """

    name: str
    planner: Planner
    gated: bool
    replans: bool = False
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
    Purpose:    Executor factory for real results in MuJoCo.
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


def play(
    params: Params,
    bench: BenchmarkParams,
    make_executor: ExecutorFactory,
    job: tuple[System, Episode],
) -> EpisodeResult:
    """
    Purpose:    One order packed by one system, independent of every other order.
    Input:      params. bench. make_executor, called once. job, the system and the episode.
    Output:     EpisodeResult.
    Complexity: One full episode; about a minute of computing in simulation.
    Hazards:    RuntimeError that names the episode if the simulation fails. The judge always
                watches the forces, also in rows without the gate, because it is the measuring
                instrument. gated only decides if it may veto beforehand.
    """
    system, episode = job
    judge = PhysicsJudge(params)
    judge.start_episode([s.item for s in episode.staged], episode.true_limits)
    try:
        return pack_order(
            episode.observed,
            system.planner,
            params,
            judge if system.gated else None,
            make_executor(params, episode, judge, system.policy),
            max_replans=bench.max_replans if system.replans else 0,
        )
    except RuntimeError as error:
        raise RuntimeError(f"{system.name}, {episode.episode_id}: {error}") from error


def _story(result: EpisodeResult) -> str:
    """
    Purpose:    Says in one line how an order ended, so a bad row can be explained.
    Input:      result, one episode.
    Output:     Status, then what broke or why the order is incomplete.
    Complexity: O(faults + vetoes) time and memory.
    Hazards:    For people only; the scoreboard uses score().
    """
    broken = [f"{f.cls} {f.tripped_metric} from {f.contact_source}" for f in result.faults]
    return ", ".join([str(result.status), *broken, *sorted(incomplete_causes(result))])


def run_systems(
    systems: Sequence[System],
    episodes: Sequence[Episode],
    params: Params,
    bench: BenchmarkParams,
    make_executor: ExecutorFactory,
    workers: int,
) -> list[ScoreRow]:
    """
    Purpose:    Packs all episodes with every system under the same conditions.
    Input:      systems. episodes. params. bench. make_executor, a fresh executor per episode.
                workers, number of processes; 1 stays in this process.
    Output:     One ScoreRow per system, same order. Prints one line per finished episode.
    Complexity: O(systems * episodes / workers) episodes.
    Hazards:    An error in one episode ends the whole run. The number of workers does not change
                the results, because every episode has its own simulation and seed.
                With several workers it sets OMP_NUM_THREADS to 1: the processes already use
                all cores, and more threads inside each would only slow them down.
    """
    jobs = list(product(systems, episodes))
    task, start = partial(play, params, bench, make_executor), time.monotonic()

    def watched(finished):
        """
        Purpose:    Shows progress while a long run is still going.
        Input:      finished, EpisodeResults in the order of jobs.
        Output:     Yields each result unchanged.
        Complexity: O(1) time and memory per result.
        Hazards:    ValueError if the number of results differs from the number of jobs.
        """
        for done, ((system, episode), result) in enumerate(zip(jobs, finished, strict=True), 1):
            print(
                f"{done}/{len(jobs)}  {time.monotonic() - start:.0f} s  {system.name}  "
                f"{episode.episode_id}: {_story(result)}",
                flush=True,
            )
            yield result

    if workers == 1:
        results = list(watched(map(task, jobs)))
    else:
        os.environ["OMP_NUM_THREADS"] = "1"
        with multiprocessing.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            results = list(watched(pool.imap(task, jobs)))
    per_system = batched(results, len(episodes))
    return [score(s.name, group) for s, group in zip(systems, per_system, strict=True)]

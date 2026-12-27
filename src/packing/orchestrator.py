"""
orchestrator.py
What:  Runs one order: plan first (Phase 1), then gate and execute each item (Phase 2).
Core:  none
Shell: run_episode
"""

from collections.abc import Sequence
from typing import Protocol

from packing.judge import PhysicsJudge
from packing.planners.base import Planner
from packing.schema import EpisodeResult, PackStep, Params, StagedItem, StepOutcome


# TYPED
class Executor(Protocol):
    """V2 implements this with the scripted gripper; RL and tests use the same shape."""

    def execute(self, step: PackStep) -> StepOutcome:
        """
        Purpose:    Phase 2: picks one item and places it, calling step_monitor() every step.
        Input:      step, an approved PackStep.
        Output:     StepOutcome. On RUPTURE the arm has already stopped.
        Complexity: Depends on the controller.
        Hazards:    Must not call a planner.
        """
        ...


def run_episode(
    observed: Sequence[StagedItem],
    planner: Planner,
    params: Params,
    judge: PhysicsJudge | None = None,
    executor: Executor | None = None,
    staging_image_png: bytes | None = None,
    max_replans: int = 0,
) -> EpisodeResult:
    """
    Purpose:    The whole brain in one call, the same for every benchmark row.
    Input:      observed, items as seen by staging.observe(). planner. params.
                judge, None turns the gate off (baselines without PhysicsJudge).
                executor, None means a dry run that only plans.
                staging_image_png, passed on to the planner.
                max_replans, planner re-queries allowed once the VETO cascade is exhausted.
    Output:     EpisodeResult. Stops at the first RUPTURE.
    Complexity: O(n^2 * slots * speeds) judge calls at worst.
    Hazards:    PlannerError from the first plan. The caller must call judge.start_episode()
                before an executor uses step_monitor().
    """
    raise NotImplementedError

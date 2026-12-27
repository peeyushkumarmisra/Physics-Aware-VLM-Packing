"""
grasp_env.py
What:  Training task: pick one random item and place it into a partly filled bag.
       The policy corrects the scripted grasp, so it starts from a working baseline.
Core:  load_ratios, step_reward, final_reward
Shell: GraspEnv, make_env
Note:  No torch here, because every environment process loads this file.
       PRIVILEGED_DIM counts what only the critic sees: item offset and speed, three load
       shares, the worst neighbour and the time left.
"""

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from packing.control.observation import ACT_DIM, AXES, observation_size
from packing.control.scripted import Phase
from packing.judge import PhysicsJudge
from packing.orchestrator import run_episode
from packing.rl.env import Transition
from packing.rl.grasp_params import GraspEnvParams, load_grasp_env_params
from packing.schema import (
    Contact,
    Item,
    Limits,
    PackStep,
    PlacedItem,
    Plan,
    PlanRequest,
    StagedItem,
    Status,
    load_params,
    sample_true_limits,
)
from packing.sim.executor import GraspExecutor, GraspRun
from packing.sim.params import load_sim_params
from packing.sim.scene import build_scene
from packing.staging import observe

PRIVILEGED_DIM = 2 * AXES + 3 + 1 + 1
MAX_RESETS = 10


class LoadRatios(NamedTuple):
    """Loads on one item as shares of its true limits; 1.0 is a rupture."""

    total: float
    peak: float
    shear: float


def load_ratios(contacts: Sequence[Contact], limits: Limits) -> LoadRatios:
    """
    Purpose:    One number per load, comparable between an egg and a can.
    Input:      contacts of one item in one physics step. limits, its true limits.
    Output:     LoadRatios.
    Complexity: O(contacts) time, O(1) memory.
    Hazards:    Not windowed, so short spikes exceed what the judge sees. Training signal only.
    """
    normal = [c.normal_force_N for c in contacts]
    return LoadRatios(
        sum(normal) / limits.max_total_normal_force_N,
        max(normal, default=0.0) / limits.max_peak_contact_force_N,
        max((c.shear_force_N for c in contacts), default=0.0) / limits.max_shear_force_N,
    )


def step_reward(load: float, warned: bool, action: np.ndarray, params: GraspEnvParams) -> float:
    """
    Purpose:    Small costs in every step: be quick, be gentle, correct only where it helps.
    Input:      load, worst load share. warned, WARNING active. action (4,). params.
    Output:     Reward, never positive, so waiting can never pay.
    Complexity: O(1) time and memory.
    Hazards:    Keep these far below reward_success, or doing nothing becomes attractive.
    """
    cost = params.penalty_step + params.penalty_load * min(load, 1.0) ** 2
    cost += params.penalty_warning * warned
    return -(cost + params.penalty_action * float(np.mean(np.square(action))))


def final_reward(
    success: bool, ruptured: bool, place_error_m: float, params: GraspEnvParams
) -> float:
    """
    Purpose:    The real goal. Judged from where the item ends up, so it cannot be tricked by
                merely going through the motions.
    Input:      success. ruptured. place_error_m, distance from the slot. params.
    Output:     Reward of the last step.
    Complexity: O(1) time and memory.
    Hazards:    None.
    """
    if ruptured:
        return -params.penalty_rupture
    if not success:
        return -params.penalty_failure
    accuracy = 1 / (1 + (place_error_m / params.accuracy_scale_m) ** 2)
    return params.reward_success + params.reward_accuracy * accuracy


class _GivenOrder:
    """Planner that keeps the order of the request, which is already random here."""

    name = "given_order"

    def plan(self, request: PlanRequest) -> Plan:
        """
        Purpose:    Fills the bag in random order, so training starts from many different bags.
        Input:      request, PlanRequest. Only the item ids are read.
        Output:     Plan in the order of the request.
        Complexity: O(n) time and memory.
        Hazards:    Only as random as the request; it ignores vetoes.
        """
        return Plan(tuple(s.item.item_id for s in request.items), self.name)


class GraspEnv:
    """
    Implements packing.rl.env.Env. One episode is one pick and place.
    item: true item of the running episode, for the evaluation per class; None before reset().
    """

    act_dim = ACT_DIM

    def __init__(self, params_path: str) -> None:
        """
        Purpose:    Loads all settings once; every reset builds a new random scene.
        Input:      params_path to params.yaml.
        Output:     None.
        Complexity: O(file size) time and memory.
        Hazards:    As the loaders.
        """
        self._params, self._sim = load_params(params_path), load_sim_params(params_path)
        self._settings: GraspEnvParams = load_grasp_env_params(params_path)
        self.obs_dim = observation_size(self._sim.gripper.fingers)
        self.critic_dim = self.obs_dim + PRIVILEGED_DIM
        self._run: GraspRun | None = None
        self._limits: dict[str, Limits] = {}
        self._steps, self._carried = 0, False
        self.item: Item | None = None

    def _task(self, rng: np.random.Generator) -> tuple[StagedItem, PackStep, list[PlacedItem]]:
        """
        Purpose:    Random but realistic start: run_episode() fills the bag, the last item is ours.
        Input:      rng.
        Output:     True staged item, its approved step, and the items already in the bag.
        Complexity: One dry run of run_episode().
        Hazards:    None; the first item always fits into the empty bag.
        """
        params, area = self._params, self._params.staging_area
        classes = list(params.profiles)
        count = int(rng.integers(1, self._settings.max_neighbors + 2))
        staged = []
        for i, pick in enumerate(rng.integers(len(classes), size=count)):
            profile = params.profiles[classes[pick]]
            margin = profile.half_extents_m[0]
            x, y = (
                c + rng.uniform(-1, 1) * (s / 2 - margin)
                for c, s in zip(area.center_m[:2], area.size_m[:2], strict=True)
            )
            z = area.center_m[2] + profile.half_extents_m[2]
            staged.append(StagedItem(Item(f"{profile.cls}_{i + 1:02d}", profile), (x, y, z)))
        observed = observe(staged, params.staging, params.profiles, rng)
        steps = run_episode(observed, _GivenOrder(), params, PhysicsJudge(params)).steps
        true = {s.item.item_id: s for s in staged}
        packed = [PlacedItem(true[s.item.item_id].item, s.target) for s in steps[:-1]]
        return true[steps[-1].item.item_id], steps[-1], packed

    def reset(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Purpose:    New scene, new hidden limits, arm at the first contact phase.
        Input:      seed; the same seed gives the same episode.
        Output:     obs (obs_dim,) and critic_obs (critic_dim,), float32.
        Complexity: One model build and some simulated seconds.
        Hazards:    Draws again if the packed items do not lie still, for example because one
                    rolled off a round top. RuntimeError if that happens MAX_RESETS times, or if
                    the arm never gets to the item, which no other draw would cure. The judge
                    starts twice, so the loads of the settling do not count.
        """
        rng, reason = np.random.default_rng(seed), ""
        for _ in range(MAX_RESETS):
            staged, step, packed = self._task(rng)
            items = [staged.item, *(p.item for p in packed)]
            self._limits = sample_true_limits(items, self._params.limit_spread, rng)
            judge = PhysicsJudge(self._params)
            judge.start_episode(items, self._limits)
            scene = build_scene(self._params, self._sim, [staged], packed, visuals=False)
            executor = GraspExecutor(self._params, self._sim, scene, judge, packed=packed)
            world, broken = executor.world, False
            for _ in range(round(self._sim.grasp.settle_s / self._sim.solver.timestep_s)):
                broken = broken or world.step().status is Status.RUPTURE
            if broken:
                reason = "an item broke or rolled away while the bag settled"
                continue
            judge.start_episode(items, self._limits)
            self.item, self._steps, self._carried = staged.item, 0, False
            self._run = executor.start(step)
            self._run.advance(np.zeros(ACT_DIM), self._settings.policy_dt_s)
            if not self._run.finished:
                return self._observe()
            # NEGATIVE SPACE
            if self._run.status is not Status.RUPTURE:
                raise RuntimeError(f"seed {seed}: the arm did not reach the item in time")
            reason = str(self._run.faults[-1])
        raise RuntimeError(f"no usable start state found for seed {seed}: {reason}")

    def _worst_load(self) -> tuple[LoadRatios, float]:
        """
        Purpose:    Shows reward and critic how close any item is to breaking.
        Input:      None.
        Output:     LoadRatios of our item, and the worst share of any other item, 0.0 without one.
        Complexity: O(contacts) time, O(items) memory.
        Hazards:    Uses the true limits; never put it into obs. Call reset() first.
        """
        contacts = self._run.world.frame.contacts
        ours = load_ratios(contacts[self.item.item_id], self._limits[self.item.item_id])
        others = [
            max(load_ratios(contacts[i], limits))
            for i, limits in self._limits.items()
            if i != self.item.item_id
        ]
        return ours, max(others, default=0.0)

    def _observe(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Purpose:    Policy input, and the critic input with simulator truth added.
        Input:      None.
        Output:     obs (obs_dim,) and critic_obs (critic_dim,), float32.
        Complexity: O(contacts) time.
        Hazards:    Truth must only ever go into the second one. The item offset is in centimetres,
                    as in the policy input.
        """
        run, obs = self._run, self._run.observation()
        frame, item_id = run.world.frame, self.item.item_id
        ours, others = self._worst_load()
        offset = np.array(frame.poses[item_id].position_m) - run.sensed.position_m
        truth = np.concatenate(
            [
                offset * 100.0,
                frame.velocities[item_id].linear_m_per_s,
                ours,
                [others, 1 - self._steps / self._settings.max_steps],
            ]
        ).astype(np.float32)
        # NEGATIVE SPACE
        assert truth.shape == (PRIVILEGED_DIM,), "size mismatch"
        return obs, np.concatenate([obs, truth])

    def story(self) -> str:
        """
        Purpose:    Lets the evaluation print why an episode failed.
        Input:      None.
        Output:     One line: slot height in mm, number of neighbours, and the story of the run.
        Complexity: As GraspRun.story().
        Hazards:    Call reset() first.
        """
        z = self._run.step.target.z - self.item.profile.half_extents_m[2]
        return (
            f"slot {1000 * z:.0f} mm up, {len(self._limits) - 1} neighbours; {self._run.story()}"
        )

    def _place_error(self) -> tuple[float, bool]:
        """
        Purpose:    Judges a placement by where the item really is.
        Input:      None.
        Output:     Distance of the item from its slot in m, and True if it lies still.
        Complexity: O(1) time, O(1) memory.
        Hazards:    Still means slower than rest_speed_m_per_s in the world frame.
        """
        frame, item_id = self._run.world.frame, self.item.item_id
        target, bag = self._run.step.target, frame.bag_pose
        slot = np.array(bag.position_m) + bag.rotation @ np.array([target.x, target.y, target.z])
        error = float(np.linalg.norm(np.array(frame.poses[item_id].position_m) - slot))
        speed = math.hypot(*frame.velocities[item_id].linear_m_per_s)
        return error, speed <= self._settings.rest_speed_m_per_s

    def step(self, action: np.ndarray) -> Transition:
        """
        Purpose:    One decision of the policy, then the simulation up to the next one.
        Input:      action (4,) float32 in [-1, 1].
        Output:     Transition. info holds success, rupture, missed, warned and place_error_m.
        Complexity: O(simulated time) physics steps.
        Hazards:    Call reset() first and after every ended episode.
        """
        run, s = self._run, self._settings
        run.advance(action, s.policy_dt_s, s.max_correction_m_per_s, s.max_grip_change)
        self._steps += 1
        ours, others = self._worst_load()
        reward = step_reward(max(*ours, others), run.warned_now, action, s)
        if not self._carried and run.script.phase is Phase.LOWER:
            self._carried = True
            reward += s.reward_grasp
        terminated = run.finished
        truncated = not terminated and self._steps >= s.max_steps
        info: dict[str, float] = {}
        if terminated or truncated:
            error, still = self._place_error()
            ruptured = run.status is Status.RUPTURE
            success = (
                terminated and run.outcome().completed and still and error <= s.place_tolerance_m
            )
            if terminated:
                reward += final_reward(success, ruptured, error, s)
            info = {
                "success": float(success),
                "rupture": float(ruptured),
                "missed": float(not success and not ruptured),
                "warned": float(bool(run.warned)),
                "place_error_m": error,
            }
        obs, critic_obs = self._observe()
        return Transition(obs, critic_obs, reward, terminated, truncated, info)


def make_env(params_path: str) -> GraspEnv:
    """
    Purpose:    Factory named in the training script, see packing.rl.env.load_factory().
    Input:      params_path to params.yaml.
    Output:     GraspEnv.
    Complexity: As GraspEnv.
    Hazards:    None.
    """
    return GraspEnv(params_path)

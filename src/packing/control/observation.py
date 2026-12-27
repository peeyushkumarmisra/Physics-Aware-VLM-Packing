"""
observation.py
What:  Packs sensor readings into the fixed-size vector the grasp policy sees.
Core:  grasp_observation
Shell: none
"""

import numpy as np

from packing.control.robot import Sensed
from packing.control.scripted import CONTACT_PHASES, ScriptedGrasp
from packing.schema import ItemProfile

ACT_DIM = 4
AXES = 3


def observation_size(fingers: int) -> int:
    """
    Purpose:    Size of the policy input, needed before the first observation exists.
    Input:      fingers of the hand.
    Output:     Length of the vector from grasp_observation().
    Complexity: O(1) time and memory.
    Hazards:    Change it together with grasp_observation(), which checks it.
    """
    motion = 2 * AXES + 2 * fingers + 2 + 2 * AXES
    item = AXES + 1 + 4
    return len(CONTACT_PHASES) + 1 + motion + item + ACT_DIM


def grasp_observation(
    sensed: Sensed, script: ScriptedGrasp, profile: ItemProfile, last_action: np.ndarray
) -> np.ndarray:
    """
    Purpose:    Gives the policy only what a real robot would know: its sensors, the phase, and
                the nominal data sheet of the item. True limits and item poses stay hidden.
    Input:      sensed. script. profile with nominal limits. last_action (4,).
    Output:     (observation_size(fingers),) float32. Order: phases, phase time, hand error,
                fingers, side push, wrist force and torque, item, last action. Lengths are
                scaled to centimetres.
    Complexity: O(fingers) time and memory.
    Hazards:    Any change here makes old checkpoints useless.
    """
    to_cm = 100.0
    limits = profile.nominal_limits
    lateral = limits.max_lateral_normal_force_N or limits.max_total_normal_force_N
    parts = [
        [float(script.phase is phase) for phase in CONTACT_PHASES],
        [script.phase_time_s],
        (script.target_m - sensed.position_m) * to_cm,
        (sensed.reference_m - sensed.position_m) * to_cm,
        (sensed.finger_radius_m - script.goal.item_radius_m) * to_cm,
        sensed.finger_force_N,
        sensed.side_push_N,
        sensed.wrist_force_N,
        sensed.wrist_torque_N_m,
        np.array(profile.half_extents_m) * to_cm,
        [profile.mass_kg],
        [script.grip_N, lateral, limits.max_peak_contact_force_N, limits.max_shear_force_N],
        last_action,
    ]
    vector = np.concatenate([np.asarray(part, dtype=np.float32) for part in parts])
    # NEGATIVE SPACE
    assert vector.shape == (observation_size(len(sensed.finger_radius_m)),), "size mismatch"
    return vector

"""
viewer.py
What:  Live window for the demo scripts.
Core:  none
Shell: live_view
"""

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import mujoco.viewer

from packing.sim.world import World

FRAMES_PER_S = 60
CLOSE_TIMEOUT_S = 5.0


@contextmanager
def live_view(world: World, enabled: bool = True) -> Iterator[None]:
    """
    Purpose:    Shows a running simulation at about real time, and closes the window cleanly.
    Input:      world. enabled, False does nothing, so scripts need no second code path.
    Output:     Context; every world.step() inside it is shown. Uses world.on_step.
    Complexity: One picture per 1/60 simulated second.
    Hazards:    Needs a display. The window draws in its own thread. If Python exits while that
                thread still draws, GLFW crashes, so the end waits for the thread.
    """
    if not enabled:
        yield
        return
    others = set(threading.enumerate())
    viewer = mujoco.viewer.launch_passive(world.model, world.data)
    drawing = [t for t in threading.enumerate() if t not in others]
    steps_per_frame = max(1, round(1 / FRAMES_PER_S / world.model.opt.timestep))
    start_s, count = time.time() - world.data.time, 0

    def draw() -> None:
        """
        Purpose:    Draws one picture when it is due and keeps to real time.
        Input:      None.
        Output:     None.
        Complexity: O(geoms) time.
        Hazards:    Does nothing once the person has closed the window.
        """
        nonlocal count
        count += 1
        if count % steps_per_frame == 0 and viewer.is_running():
            viewer.sync()
            time.sleep(max(0.0, start_s + world.data.time - time.time()))

    world.on_step = draw
    try:
        yield
    finally:
        world.on_step = None
        viewer.close()
        for thread in drawing:
            thread.join(CLOSE_TIMEOUT_S)

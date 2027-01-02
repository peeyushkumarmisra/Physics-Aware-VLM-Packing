"""
conftest.py
What:  Fixtures that several test files share.
"""

import mujoco
import pytest


@pytest.fixture(scope="session")
def gl():
    """
    Purpose:    Keeps plain `pytest` green on machines where MuJoCo cannot draw.
    Input:      None.
    Output:     None; skips the test if an empty scene cannot get a GL context.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Each backend fails with its own error type, hence the broad except.
    """
    try:
        mujoco.Renderer(mujoco.MjSpec().compile()).close()
    except Exception as error:
        pytest.skip(f"no headless GL backend, try MUJOCO_GL=egl: {error}")

"""LIBERO simulator wrapper that follows the standard evaluation protocol.

Software rendering is what makes LIBERO slow on a CPU (about 5 two-camera
frames per second against 37-60 physics steps), and a policy that predicts
action chunks only looks at the scene once per chunk. So the cameras are
switched off inside `step` and rendered on demand in `observe`.
"""

from __future__ import annotations

import math
import os

# Must be set before mujoco or robosuite are imported.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np  # noqa: E402

# On mujoco 3.8.1 some of the benchmark's start states do not settle correctly
# (objects slide or are launched off the table), so every score would be wrong.
REQUIRED_MUJOCO = "3.3.2"


def require_mujoco() -> None:
    """Refuse to simulate on any other mujoco. Checked when an env is built, not
    at import, because training and data loading use this module without physics."""
    import mujoco

    if mujoco.__version__ != REQUIRED_MUJOCO:
        raise RuntimeError(
            f"LIBERO needs mujoco {REQUIRED_MUJOCO}, found {mujoco.__version__}: "
            f'uv pip install --python .venv/bin/python "mujoco=={REQUIRED_MUJOCO}"'
        )


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

# Policy step limits used by OpenVLA and openpi; the settle steps are extra.
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
SETTLE_STEPS = 10
NOOP_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
RESOLUTION = 256
CAMERAS = {"image": "agentview", "wrist_image": "robot0_eye_in_hand"}


def quat_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    """(x, y, z, w) quaternion to axis-angle, as robosuite and openpi compute it."""
    w = float(np.clip(quat[3], -1.0, 1.0))
    denominator = math.sqrt(1.0 - w * w)
    if math.isclose(denominator, 0.0):
        return np.zeros(3, dtype=np.float32)
    return (np.asarray(quat[:3]) * 2.0 * math.acos(w) / denominator).astype(np.float32)


def get_suite(suite_name: str):
    from libero.libero import benchmark

    return benchmark.get_benchmark_dict()[suite_name]()


class LiberoEnv:
    """One LIBERO task. `observe` returns images and state in the training data's conventions."""

    def __init__(self, suite_name: str, task_id: int, seed: int = 0):
        require_mujoco()
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.suite_name = suite_name
        suite = get_suite(suite_name)
        task = suite.get_task(task_id)
        self.task_name, self.instruction = task.name, task.language
        self.init_states = suite.get_task_init_states(task_id)
        self.env = OffScreenRenderEnv(
            bddl_file_name=os.path.join(
                get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
            ),
            camera_heights=RESOLUTION,
            camera_widths=RESOLUTION,
        )
        self.env.seed(seed)
        self._robosuite = self.env.env
        for name, observable in self._robosuite._observables.items():
            if name.endswith("_image"):
                observable.set_enabled(False)
                observable.set_active(False)
        self._low_dim: dict = {}

    def reset(self, init_state: np.ndarray, settle_steps: int = SETTLE_STEPS) -> None:
        """Start an episode from a recorded simulator state and let objects settle."""
        # Reseeding before every episode makes each one independent of which
        # episodes this env ran before, so results do not depend on worker order.
        self.env.seed(0)
        self.env.reset()
        self._low_dim = self.env.set_init_state(init_state)
        for _ in range(settle_steps):
            self.step(NOOP_ACTION)

    def step(self, action) -> bool:
        """Advance one control step without rendering. Returns whether the task is solved."""
        self._low_dim, _, done, _ = self.env.step(list(action))
        return bool(done)

    def observe(self) -> dict:
        images = {}
        for key, camera in CAMERAS.items():
            frame = self._robosuite.sim.render(
                camera_name=camera, height=RESOLUTION, width=RESOLUTION
            )
            # The training data stores both cameras rotated by 180 degrees.
            images[key] = np.ascontiguousarray(frame[::-1, ::-1])
        low = self._low_dim
        state = np.concatenate(
            [
                low["robot0_eef_pos"],
                quat_to_axis_angle(low["robot0_eef_quat"]),
                low["robot0_gripper_qpos"],
            ]
        ).astype(np.float32)
        return {"images": images, "state": state}

    def close(self) -> None:
        self.env.close()

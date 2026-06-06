"""Env-only smoke test for LIBERO-Mem.

Confirms: (1) LIBERO-Mem (with Sequence op) imports, (2) a libero_mem env
builds, (3) reset/step works, (4) Sequence-based done + get_satisfied_subgoals()
run.  No policy/model involved.

Run (example):
    PYTHONPATH=/path/to/libero-mem \\
    LIBERO_CONFIG_PATH=/path/to/.libero-mem MUJOCO_GL=egl \\
    python scripts/libero_mem_smoke_test.py
"""
import os
import sys

_libero_path = os.environ.get("LIBERO_PYTHONPATH")
if _libero_path:
    sys.path.insert(0, _libero_path)

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import libero
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

print("[smoke] libero package:", libero.__file__)

bm = benchmark.get_benchmark_dict()["libero_mem"](task_order_index=22)
names = bm.get_task_names()
print("[smoke] libero_mem tasks (%d):" % len(names))
for i, n in enumerate(names):
    print("   ", i, n)

# Pick a task that has a pregenerated init state.
have_init = {
    "KITCHEN_SCENE1_1_pick_up_the_bowl_and_place_it_back_on_the_plate",
    "KITCHEN_SCENE1_7_swap_the_2_bowls_on_their_plates_using_the_empty_plate",
    "KITCHEN_SCENE1_8_rotate_the_3_bowls_on_their_plates_from_left_to_right_using_the_empty_plate",
    "KITCHEN_SCENE1_9_put_the_cream_cheese_in_the_nearest_basket_and_place_that_basket_in_the_center",
}
idx = next(i for i, n in enumerate(names) if n in have_init)
print("[smoke] using task idx=%d name=%s" % (idx, names[idx]))

bddl = bm.get_task_bddl_file_path(idx)
print("[smoke] bddl:", bddl)
init_states = bm.get_task_init_states(idx)
print("[smoke] init_states shape:", np.asarray(init_states).shape)

env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
env.seed(0)
env.reset()
env.set_init_state(init_states[0])

# Step with a no-op-ish action (open gripper, no motion).
done = False
for t in range(20):
    obs, reward, done, info = env.step([0, 0, 0, 0, 0, 0, -1])
print("[smoke] after 20 zero-steps: done =", done)

# Reach into the underlying problem to exercise Sequence bookkeeping.
prob = getattr(env, "env", env)
for attr in ("get_satisfied_subgoals", "get_goal_sequence_len", "_check_success"):
    fn = getattr(prob, attr, None)
    if callable(fn):
        try:
            print("[smoke] %s() ->" % attr, fn())
        except Exception as e:
            print("[smoke] %s() raised %s: %s" % (attr, type(e).__name__, e))
    else:
        print("[smoke] %s not found on problem" % attr)

env.close()
print("[smoke] OK: LIBERO-Mem env built and stepped successfully.")

"""Headless initial-state generator for LIBERO-Mem tasks.

The official mem_1_develop_init_states.py is interactive (cv2 GUI + manual 's'
key) and needs a display, which is infeasible on a headless server.  Each init
state is simply the flattened MuJoCo sim state right after env.reset() (the BDDL
placement initializer randomizes object poses within the declared init regions).
So we generate them headlessly: reset repeatedly, reject plate-plate collisions
(mirroring the official collision check), and save the post-reset states as a
torch `.pruned_init` tensor identical in format to the shipped files.

Run (example):
    PYTHONPATH=/path/to/libero-mem \\
    LIBERO_CONFIG_PATH=/path/to/.libero-mem MUJOCO_GL=egl \\
    python scripts/gen_libero_mem_init_states.py --n 50 --tasks 2,3,4,5,6,10
"""
import argparse
import os
import sys

_libero_path = os.environ.get("LIBERO_PYTHONPATH")
if _libero_path:
    sys.path.insert(0, _libero_path)

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import torch

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def has_plate_plate_collision(env) -> bool:
    sim = env.env.sim
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        g1 = sim.model.geom_id2name(c.geom1) or ""
        g2 = sim.model.geom_id2name(c.geom2) or ""
        if "plate" in g1 and "plate" in g2:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="init states per task")
    ap.add_argument("--tasks", type=str, default="2,3,4,5,6,10",
                    help="comma-separated KITCHEN_SCENE1_<k> task numbers to generate")
    ap.add_argument("--max_tries_mult", type=int, default=20)
    args = ap.parse_args()

    want_nums = {int(x) for x in args.tasks.split(",") if x.strip()}

    bm = benchmark.get_benchmark_dict()["libero_mem"](task_order_index=22)
    names = bm.get_task_names()
    init_dir = os.path.join(get_libero_path("init_states"), "libero_mem")
    os.makedirs(init_dir, exist_ok=True)

    for idx, name in enumerate(names):
        # name like KITCHEN_SCENE1_3_lift_the_bowl...
        try:
            knum = int(name.split("SCENE1_")[1].split("_")[0])
        except Exception:
            continue
        if knum not in want_nums:
            continue

        out_path = os.path.join(init_dir, name + ".pruned_init")
        bddl = bm.get_task_bddl_file_path(idx)
        print(f"\n[gen] task idx={idx} k={knum} name={name}")
        print(f"[gen] bddl={bddl}")

        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
        states = []
        tries = 0
        max_tries = args.n * args.max_tries_mult
        while len(states) < args.n and tries < max_tries:
            tries += 1
            env.seed(tries)
            env.reset()
            if has_plate_plate_collision(env):
                continue
            states.append(env.get_sim_state().astype(np.float64))
        env.close()

        arr = np.asarray(states, dtype=np.float64)
        torch.save(arr, out_path)
        print(f"[gen] saved {arr.shape} -> {out_path} (tries={tries})")


if __name__ == "__main__":
    main()

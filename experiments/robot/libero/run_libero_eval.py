"""
run_libero_eval.py

Evaluates a trained policy in a LIBERO simulation benchmark task suite.
"""

import base64
import io
import json
import logging
import os
import re
import sys
import urllib.request
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Union

import draccus
import numpy as np
import tqdm
from libero.libero import benchmark

# (Optional) Registers LiLo-VLA suites (ultra_long*, libero_long_plus_plus*) into
# LIBERO's benchmark system. LiLo-VLA is deprecated (not reproducible); standard
# LIBERO suites (libero_10 = LIBERO-Long, libero_90, ...) work without it.
try:
    import lilo_vla.benchmark  # noqa: F401
except Exception as _lilo_exc:  # pragma: no cover - optional dependency
    logging.getLogger(__name__).warning(
        "lilo_vla not available (%s); LiLo suites (ultra_long*, "
        "libero_long_plus_plus*) will be unavailable. Standard LIBERO suites "
        "are unaffected.",
        _lilo_exc,
    )

import wandb

# Append current directory so that interpreter can find experiments.robot
sys.path.append("../..")
from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    get_libero_wrist_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.openvla_utils import (
    get_action_head,
    get_noisy_action_projector,
    get_processor,
    get_proprio_projector,
    resize_image_for_policy,
)
from experiments.robot.robot_utils import (
    DATE_TIME,
    get_action,
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)
from prismatic.vla.constants import NUM_ACTIONS_CHUNK


# Define task suite constants
class TaskSuite(str, Enum):
    LIBERO_SPATIAL = "libero_spatial"
    LIBERO_OBJECT = "libero_object"
    LIBERO_GOAL = "libero_goal"
    LIBERO_10 = "libero_10"
    LIBERO_90 = "libero_90"
    # LiLo-VLA suites (registered via `import lilo_vla.benchmark`)
    LIBERO_LONG_PP = "libero_long_plus_plus"
    LIBERO_LONG_PP_VARIANT = "libero_long_plus_plus_variant"
    LIBERO_LONG_PP_ALL = "libero_long_plus_plus_all"
    ULTRA_LONG = "ultra_long"
    ULTRA_LONG_VARIANT_1 = "ultra_long_variant_1"
    ULTRA_LONG_VARIANT_2 = "ultra_long_variant_2"
    ULTRA_LONG_ALL = "ultra_long_all"
    # LIBERO-Mem suites (registered via LIBERO-Mem's `libero` package on PYTHONPATH)
    LIBERO_MEM = "libero_mem"
    LIBERO_RELATION = "libero_relation"


# Define max steps for each task suite
TASK_MAX_STEPS = {
    TaskSuite.LIBERO_SPATIAL: 220,  # longest training demo has 193 steps
    TaskSuite.LIBERO_OBJECT: 280,  # longest training demo has 254 steps
    TaskSuite.LIBERO_GOAL: 300,  # longest training demo has 270 steps
    TaskSuite.LIBERO_10: 520,  # longest training demo has 505 steps
    TaskSuite.LIBERO_90: 400,  # longest training demo has 373 steps
    # LiLo-VLA suites: long-horizon compositions, so allow generous budgets.
    # Suite 1 (LIBERO-Long++) chains ~2 LIBERO-10-style skills -> ~2x libero_10.
    TaskSuite.LIBERO_LONG_PP: 1040,
    TaskSuite.LIBERO_LONG_PP_VARIANT: 1040,
    TaskSuite.LIBERO_LONG_PP_ALL: 1040,
    # Suite 2 (Ultra-Long) chains up to 16 atomic skills (~150 steps each).
    TaskSuite.ULTRA_LONG: 2400,
    TaskSuite.ULTRA_LONG_VARIANT_1: 2400,
    TaskSuite.ULTRA_LONG_VARIANT_2: 2400,
    TaskSuite.ULTRA_LONG_ALL: 2400,
    # LIBERO-Mem: counting tasks repeat a pick-place up to 7x (~150 steps each)
    # plus swaps/rotations; allow a generous budget.
    TaskSuite.LIBERO_MEM: 1500,
    TaskSuite.LIBERO_RELATION: 1500,
}


# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


@dataclass
class GenerateConfig:
    # fmt: off

    #################################################################################################################
    # Model-specific parameters
    #################################################################################################################
    model_family: str = "openvla"                    # Model family
    pretrained_checkpoint: Union[str, Path] = ""     # Pretrained checkpoint path

    use_l1_regression: bool = True                   # If True, uses continuous action head with L1 regression objective
    use_diffusion: bool = False                      # If True, uses continuous action head with diffusion modeling objective (DDIM)
    num_diffusion_steps_train: int = 50              # (When `diffusion==True`) Number of diffusion steps used for training
    num_diffusion_steps_inference: int = 50          # (When `diffusion==True`) Number of diffusion steps used for inference
    use_film: bool = False                           # If True, uses FiLM to infuse language inputs into visual features
    num_images_in_input: int = 2                     # Number of images in the VLA input (default: 1)
    use_proprio: bool = True                         # Whether to include proprio state in input

    center_crop: bool = True                         # Center crop? (if trained w/ random crop image aug)
    num_open_loop_steps: int = 8                     # Number of actions to execute open-loop before requerying policy

    lora_rank: int = 32                              # Rank of LoRA weight matrix (MAKE SURE THIS MATCHES TRAINING!)

    unnorm_key: Union[str, Path] = ""                # Action un-normalization key

    load_in_8bit: bool = False                       # (For OpenVLA only) Load with 8-bit quantization
    load_in_4bit: bool = False                       # (For OpenVLA only) Load with 4-bit quantization

    # Training-free in-context memory (Phase 3 / Alternative A: Action History Buffer)
    use_action_history_memory: bool = False          # If True, append recent executed actions to language prompt
    action_history_len: int = 16                     # Number of past executed actions to keep in memory
    action_history_mode: str = "semantic"            # "semantic" (coarse tokens) or "raw" (numeric values)
    action_history_decimals: int = 2                 # Decimal precision in raw mode
    action_history_max_chars: int = 512              # Hard cap for injected memory text to avoid context blow-up
    action_history_log_queries: int = 2              # Log first N memory-augmented queries per episode

    # Training-free in-context memory (Phase 3 / Alternative B: progress tracking)
    # B0 = "oracle" progress derived from the simulator's BDDL goal predicates
    # (upper bound for any VLM critic). Tests whether progress info injected into
    # the language prompt helps long-horizon execution, or whether prompt
    # perturbation hurts (as observed for Alternative A).
    use_progress_memory: bool = False                # If True, inject goal-progress info into the language prompt
    progress_mode: str = "next"                      # "next" (only the next unmet subgoal), "narrow" (all remaining subgoals), or "append" (full task + progress note)
    progress_refresh_every: int = 0                  # Oracle inject refresh: 0=every requery; 5=oracle@5 (match VLM track cadence)
    progress_log_queries: int = 3                    # Log first N progress-augmented queries per episode

    # Alternative B (real): VLM critic. Qwen estimates n_done from vision only;
    # inject strings are assembled in code (same function as oracle). Plan comes
    # from BDDL (not VLM). Sim goal states are logged for tracking accuracy.
    use_vlm_critic: bool = False                     # If True, query the VLM critic server for progress
    vlm_server_url: str = "http://127.0.0.1:8000"    # Base URL of the running vlm_critic_server.py
    vlm_track_every: int = 5                         # Call /track every N policy requeries
    vlm_plan_source: str = "bddl"                    # "bddl" (BDDL phrases, default), "task", or "scene" (VLM /plan ablation)
    vlm_inject_mode: str = "narrow"                  # Inject format; must match oracle narrow for fair compare
    vlm_log_queries: int = 4                         # Log first N VLM interactions per episode
    vlm_timeout: float = 30.0                        # HTTP timeout (seconds) per VLM call
    vlm_track_bootstrap_zero: bool = True            # First track: use k=0 for inject (ignore VLM)
    vlm_track_max_jump: int = 1                      # Max k increase per track call (monotonic guard)

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = TaskSuite.LIBERO_SPATIAL  # Task suite
    task_ids: str = ""                               # Comma-separated task indices to run (empty = all). Useful for smoke tests / subsets.
    num_steps_wait: int = 10                         # Number of steps to wait for objects to stabilize in sim
    num_trials_per_task: int = 50                    # Number of rollouts per task
    initial_states_path: str = "DEFAULT"             # "DEFAULT", or path to initial states JSON file
    env_img_res: int = 256                           # Resolution for environment images (not policy input resolution)

    #################################################################################################################
    # Utils
    #################################################################################################################
    run_id_note: Optional[str] = None                # Extra note to add to end of run ID for logging
    local_log_dir: str = "./experiments/logs"        # Local directory for eval logs

    use_wandb: bool = False                          # Whether to also log results in Weights & Biases
    wandb_entity: str = "your-wandb-entity"          # Name of WandB entity
    wandb_project: str = "your-wandb-project"        # Name of WandB project

    seed: int = 7                                    # Random Seed (for reproducibility)

    # fmt: on


def validate_config(cfg: GenerateConfig) -> None:
    """Validate configuration parameters."""
    assert cfg.pretrained_checkpoint is not None, "pretrained_checkpoint must not be None!"

    if "image_aug" in str(cfg.pretrained_checkpoint):
        assert cfg.center_crop, "Expecting `center_crop==True` because model was trained with image augmentations!"

    assert not (cfg.load_in_8bit and cfg.load_in_4bit), "Cannot use both 8-bit and 4-bit quantization!"
    assert cfg.action_history_len > 0, "action_history_len must be > 0"
    assert cfg.action_history_decimals >= 0, "action_history_decimals must be >= 0"
    assert cfg.action_history_max_chars > 0, "action_history_max_chars must be > 0"
    assert cfg.action_history_mode in {"semantic", "raw"}, (
        f"Invalid action_history_mode={cfg.action_history_mode}; use one of: semantic, raw"
    )
    assert cfg.progress_mode in {"next", "narrow", "append"}, (
        f"Invalid progress_mode={cfg.progress_mode}; use one of: next, narrow, append"
    )
    assert cfg.progress_refresh_every >= 0, "progress_refresh_every must be >= 0"
    assert cfg.vlm_plan_source in {"bddl", "task", "scene"}, (
        f"Invalid vlm_plan_source={cfg.vlm_plan_source}; use one of: bddl, task, scene"
    )
    assert cfg.vlm_inject_mode in {"next", "narrow"}, (
        f"Invalid vlm_inject_mode={cfg.vlm_inject_mode}; use one of: next, narrow"
    )
    assert not (cfg.use_vlm_critic and cfg.use_progress_memory), (
        "Use only one of use_vlm_critic / use_progress_memory at a time"
    )

    # Validate task suite
    assert cfg.task_suite_name in [suite.value for suite in TaskSuite], f"Invalid task suite: {cfg.task_suite_name}"


def initialize_model(cfg: GenerateConfig):
    """Initialize model and associated components."""
    # Load model
    model = get_model(cfg)

    # Load proprio projector if needed
    proprio_projector = None
    if cfg.use_proprio:
        proprio_projector = get_proprio_projector(
            cfg,
            model.llm_dim,
            proprio_dim=8,  # 8-dimensional proprio for LIBERO
        )

    # Load action head if needed
    action_head = None
    if cfg.use_l1_regression or cfg.use_diffusion:
        action_head = get_action_head(cfg, model.llm_dim)

    # Load noisy action projector if using diffusion
    noisy_action_projector = None
    if cfg.use_diffusion:
        noisy_action_projector = get_noisy_action_projector(cfg, model.llm_dim)

    # Get OpenVLA processor if needed
    processor = None
    if cfg.model_family == "openvla":
        processor = get_processor(cfg)
        check_unnorm_key(cfg, model)

    return model, action_head, proprio_projector, noisy_action_projector, processor


# These suites reuse LIBERO-10 atomic skills (kitchen objects), so they share
# LIBERO-10's action normalization statistics (the suites themselves are not in
# `norm_stats`). Covers deprecated LiLo-VLA suites and the LIBERO-Mem suites.
LILO_SUITES = {
    TaskSuite.LIBERO_LONG_PP.value,
    TaskSuite.LIBERO_LONG_PP_VARIANT.value,
    TaskSuite.LIBERO_LONG_PP_ALL.value,
    TaskSuite.ULTRA_LONG.value,
    TaskSuite.ULTRA_LONG_VARIANT_1.value,
    TaskSuite.ULTRA_LONG_VARIANT_2.value,
    TaskSuite.ULTRA_LONG_ALL.value,
    TaskSuite.LIBERO_MEM.value,
    TaskSuite.LIBERO_RELATION.value,
}


def check_unnorm_key(cfg: GenerateConfig, model) -> None:
    """Check that the model contains the action un-normalization key."""
    # Initialize unnorm_key
    unnorm_key = cfg.task_suite_name

    # These suites are not training datasets; map them to LIBERO-10's stats.
    if unnorm_key in LILO_SUITES:
        unnorm_key = TaskSuite.LIBERO_10.value

    # In some cases, the key must be manually modified (e.g. after training on a modified version of the dataset
    # with the suffix "_no_noops" in the dataset name)
    if unnorm_key not in model.norm_stats and f"{unnorm_key}_no_noops" in model.norm_stats:
        unnorm_key = f"{unnorm_key}_no_noops"

    assert unnorm_key in model.norm_stats, f"Action un-norm key {unnorm_key} not found in VLA `norm_stats`!"

    # Set the unnorm_key in cfg
    cfg.unnorm_key = unnorm_key


def setup_logging(cfg: GenerateConfig):
    """Set up logging to file and optionally to wandb."""
    # Create run ID
    run_id = f"EVAL-{cfg.task_suite_name}-{cfg.model_family}-{DATE_TIME}"
    if cfg.run_id_note is not None:
        run_id += f"--{cfg.run_id_note}"

    # Set up local logging
    os.makedirs(cfg.local_log_dir, exist_ok=True)
    local_log_filepath = os.path.join(cfg.local_log_dir, run_id + ".txt")
    log_file = open(local_log_filepath, "w")
    logger.info(f"Logging to local log file: {local_log_filepath}")

    # Initialize Weights & Biases logging if enabled
    if cfg.use_wandb:
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=run_id,
        )

    return log_file, local_log_filepath, run_id


def log_message(message: str, log_file=None):
    """Log a message to console and optionally to a log file."""
    logger.info(message)
    if log_file:
        log_file.write(message + "\n")
        log_file.flush()


def load_initial_states(cfg: GenerateConfig, task_suite, task_id: int, log_file=None):
    """Load initial states for the given task."""
    # Get default initial states
    initial_states = task_suite.get_task_init_states(task_id)

    # If using custom initial states, load them from file
    if cfg.initial_states_path != "DEFAULT":
        with open(cfg.initial_states_path, "r") as f:
            all_initial_states = json.load(f)
        log_message(f"Using initial states from {cfg.initial_states_path}", log_file)
        return initial_states, all_initial_states
    else:
        log_message("Using default initial states", log_file)
        return initial_states, None


def prepare_observation(obs, resize_size):
    """Prepare observation for policy input."""
    # Get preprocessed images
    img = get_libero_image(obs)
    wrist_img = get_libero_wrist_image(obs)

    # Resize images to size expected by model
    img_resized = resize_image_for_policy(img, resize_size)
    wrist_img_resized = resize_image_for_policy(wrist_img, resize_size)

    # Prepare observations dict
    observation = {
        "full_image": img_resized,
        "wrist_image": wrist_img_resized,
        "state": np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        ),
    }

    return observation, img  # Return both processed observation and original image for replay


def process_action(action, model_family):
    """Process action before sending to environment."""
    # Normalize gripper action [0,1] -> [-1,+1] because the environment expects the latter
    action = normalize_gripper_action(action, binarize=True)

    # [OpenVLA] The dataloader flips the sign of the gripper action to align with other datasets
    # (0 = close, 1 = open), so flip it back (-1 = open, +1 = close) before executing the action
    if model_family == "openvla":
        action = invert_gripper_action(action)

    return action


def _semantic_action_token(action: np.ndarray) -> str:
    """Convert 7D action into coarse text tokens for compact memory prompts."""
    # action: [dx, dy, dz, droll, dpitch, dyaw, gripper]
    dx, dy, dz, droll, dpitch, dyaw, grip = [float(x) for x in action[:7]]
    pos_thresh = 0.04
    rot_thresh = 0.06

    def tri(v, pos, neg, thresh):
        if v > thresh:
            return pos
        if v < -thresh:
            return neg
        return "hold"

    x_tok = tri(dx, "x+", "x-", pos_thresh)
    y_tok = tri(dy, "y+", "y-", pos_thresh)
    z_tok = tri(dz, "z+", "z-", pos_thresh)
    r_tok = tri(droll, "roll+", "roll-", rot_thresh)
    p_tok = tri(dpitch, "pitch+", "pitch-", rot_thresh)
    yawr_tok = tri(dyaw, "yaw+", "yaw-", rot_thresh)
    g_tok = "close" if grip > 0 else "open"
    return f"pos[{x_tok},{y_tok},{z_tok}] rot[{r_tok},{p_tok},{yawr_tok}] grip[{g_tok}]"


def _raw_action_token(action: np.ndarray, decimals: int) -> str:
    """Convert 7D action into compact numeric text."""
    rounded = [f"{float(v):.{decimals}f}" for v in action[:7]]
    return f"[{', '.join(rounded)}]"


def build_action_history_prompt(cfg: GenerateConfig, action_history: deque) -> str:
    """Build history text injected into the instruction prompt."""
    if len(action_history) == 0:
        return ""

    if cfg.action_history_mode == "raw":
        tokens = [_raw_action_token(action, cfg.action_history_decimals) for action in action_history]
    else:
        tokens = [_semantic_action_token(action) for action in action_history]

    # Keep only the most recent actions and cap chars to avoid context explosion.
    history_text = " | ".join(tokens[-cfg.action_history_len :])
    if len(history_text) > cfg.action_history_max_chars:
        history_text = history_text[-cfg.action_history_max_chars :]
    return f"Recent action history: {history_text}"


# ---------------------------------------------------------------------------
# Alternative B (B0): oracle progress from BDDL goal predicates
# ---------------------------------------------------------------------------

_REGION_SUFFIXES = (
    "_contain_region",
    "_cook_region",
    "_bottom_region",
    "_top_region",
    "_middle_region",
    "_heating_region",
    "_region",
)

# Map raw BDDL object roots (asset identifiers) to the natural vocabulary the
# policy was actually trained on. Using raw asset names like "akita_black_bowl"
# is out-of-distribution; the LIBERO instructions say "black bowl".
_OBJECT_VOCAB = {
    "akita_black_bowl": "black bowl",
    "white_bowl": "white bowl",
    "cream_cheese": "cream cheese",
    "alphabet_soup": "alphabet soup",
    "tomato_sauce": "tomato sauce",
    "butter": "butter",
    "milk": "milk",
    "orange_juice": "orange juice",
    "salad_dressing": "salad dressing",
    "bbq_sauce": "bbq sauce",
    "ketchup": "ketchup",
    "moka_pot": "moka pot",
    "chocolate_pudding": "chocolate pudding",
    "wine_bottle": "wine bottle",
    "flat_stove": "stove",
    "wooden_cabinet": "cabinet",
    "wooden_two_layer_shelf": "shelf",
    "basket": "basket",
    "plate": "plate",
    "white_yellow_mug": "yellow and white mug",
    "yellow_white_mug": "yellow and white mug",
    "white_and_yellow_mug": "yellow and white mug",
    "white_mug": "white mug",
    "red_coffee_mug": "red coffee mug",
    "porcelain_mug": "porcelain mug",
    "microwave": "microwave",
    "chefmate_8_frypan": "frying pan",
    "frying_pan": "frying pan",
    "new_layout_block": "block",
    "book": "book",
    "caddy": "caddy",
}


def _natural_region_phrase(name: str):
    """Return a natural-language phrase for special container regions, else None."""
    s = str(name)
    m = re.search(r"(top|middle|bottom)_region", s)
    if "wooden_cabinet" in s and m:
        return f"{m.group(1)} drawer of the cabinet"
    if "wooden_two_layer_shelf" in s and m:
        return f"{m.group(1)} shelf"
    if "microwave" in s:
        return "microwave"
    return None


def _clean_object_name(name: str) -> str:
    """Turn a BDDL object/region identifier into the policy's natural vocabulary."""
    s = str(name)

    # Special multi-word region phrasings (drawers, shelves, microwave).
    special = _natural_region_phrase(s)
    if special is not None:
        return special

    # Strip region suffixes (e.g. "..._contain_region", "..._cook_region").
    for suf in _REGION_SUFFIXES:
        if s.endswith(suf):
            s = s[: -len(suf)]
            break
    # Strip a single trailing instance index like "_1" so identical objects
    # collapse to one natural noun (LIBERO instructions are not numbered).
    s = re.sub(r"_\d+$", "", s)

    # Map asset root to natural vocabulary if known; otherwise prettify.
    if s in _OBJECT_VOCAB:
        return _OBJECT_VOCAB[s]
    return s.replace("_", " ").strip()


def _predicate_to_phrase(state) -> str:
    """Build an imperative natural-language phrase for one BDDL goal predicate.

    ``state`` is a parsed predicate like ["on", a, b], ["in", a, b] or
    ["turnon", a]. Names are lowercased by the BDDL parser.
    """
    pred = str(state[0]).lower()
    if len(state) == 3:
        a = _clean_object_name(state[1])
        b = _clean_object_name(state[2])
        if pred == "on":
            return f"put the {a} on the {b}"
        if pred == "in":
            return f"put the {a} in the {b}"
        return f"{pred} the {a} and the {b}"
    a = _clean_object_name(state[1])
    if pred in ("turnon",):
        return f"turn on the {a}"
    if pred in ("turnoff",):
        return f"turn off the {a}"
    if pred in ("open",):
        return f"open the {a}"
    if pred in ("close", "closed"):
        return f"close the {a}"
    if pred in ("up",):
        return f"pick up the {a}"
    return f"{pred} the {a}"


def _get_goal_states(env):
    """Return the parsed BDDL goal predicate list from the underlying problem env."""
    try:
        return env.env.parsed_problem["goal_state"]
    except Exception:
        return None


def _is_sequence_goal(goal_states) -> bool:
    """True if the BDDL goal uses LIBERO-Mem's `(sequence ...)` / `(or ...)` ops."""
    try:
        return goal_states[0][0] in ("sequence", "or")
    except Exception:
        return False


def count_goal_satisfied(env, goal_states):
    """Count current goal progress as (n_satisfied, n_total).

    Used for Average Progress (AP), a partial-credit metric that is informative
    on long-horizon tasks where the binary success rate is often 0.

    Two goal structures are handled:
    - LIBERO-Mem `(sequence ...)` / `(or ...)` goals (e.g. "place it back 3
      times"): progress = #completed ordered subgoals / sequence length, read
      from the environment's native subgoal bookkeeping (`_satisfied_subgoals`).
      The flat predicate count is meaningless here because the same predicate
      must toggle multiple times.
    - Flat `(and ...)` conjunction goals (libero_10, ultra_long, ...): progress
      = #satisfied primitive predicates / #predicates.
    """
    if not goal_states:
        return 0, 0

    prob = getattr(env, "env", env)

    if _is_sequence_goal(goal_states):
        try:
            n_total = int(prob.get_goal_sequence_len())
            n_done = min(len(prob._satisfied_subgoals), n_total)
            return n_done, n_total
        except Exception:
            # Fall through to predicate counting if native API is unavailable.
            pass

    n_done = 0
    for state in goal_states:
        try:
            if bool(prob._eval_predicate(state)):
                n_done += 1
        except Exception:
            pass
    return n_done, len(goal_states)


# ---------------------------------------------------------------------------
# LIBERO-Mem (sequence/or goals): native subgoal bookkeeping.
#
# Counting tasks (e.g. "place it back 3 times") encode their goal as
# `(sequence sg1 sg2 ... sgN)` -- the SAME predicate toggled N times. The
# env only advances its subgoal timers (`_sub_goal_live_time` /
# `_nonlive_time` -> `_satisfied_subgoals`) when `_check_success(inc=True)` is
# called every step. Plain `env.step()` calls `_check_success(inc=False)`, so
# without driving `inc=True` ourselves the sequence `done`/progress is ALWAYS
# 0 regardless of the policy (see proposal §7). We mirror the benchmark
# authors' eval (scripts/mem_5_run_evaluation_env_gt.py): reset progress after
# the initial state is set, then call `_check_success(inc=True)` each step and
# latch full success; AP becomes the tiered metric.
# ---------------------------------------------------------------------------

def _seq_reset_progress(env) -> None:
    """Reset LIBERO-Mem subgoal bookkeeping (after reset + set_init_state)."""
    prob = getattr(env, "env", env)
    fn = getattr(prob, "reset_subgoal_progress", None)
    if callable(fn):
        try:
            fn()
        except Exception:
            pass


def _seq_step_success(env) -> bool:
    """Advance sequence bookkeeping by one step; return True iff fully complete."""
    prob = getattr(env, "env", env)
    try:
        return bool(prob._check_success(inc=True))
    except Exception:
        return False


def _seq_progress(env):
    """Return (n_satisfied_subgoals, goal_sequence_len) from native bookkeeping."""
    prob = getattr(env, "env", env)
    try:
        n_total = int(prob.get_goal_sequence_len())
    except Exception:
        n_total = 0
    n_done = 0
    fn = getattr(prob, "get_satisfied_subgoals", None)
    if callable(fn):
        try:
            n_done = len(fn())
        except Exception:
            n_done = 0
    if n_done == 0:
        try:
            n_done = len(prob._satisfied_subgoals)
        except Exception:
            n_done = 0
    if n_total:
        n_done = min(n_done, n_total)
    return n_done, n_total


def _seq_overshot(env) -> bool:
    """True if the policy completed then disturbed the final subgoal (hard fail)."""
    prob = getattr(env, "env", env)
    return bool(getattr(prob, "_overshot", False))


def _join_phrases(phrases) -> str:
    phrases = [p for p in phrases if p]
    if not phrases:
        return ""
    if len(phrases) == 1:
        return phrases[0]
    if len(phrases) == 2:
        return f"{phrases[0]} and then {phrases[1]}"
    return ", then ".join(phrases[:-1]) + ", and then " + phrases[-1]


def _leaf_predicate_from_subgoal(subgoal):
    """Return a primitive BDDL predicate list from an ``(and ...)`` sequence step."""
    if not subgoal:
        return None
    op = str(subgoal[0]).lower()
    if op == "and":
        for child in subgoal[1:]:
            if isinstance(child, (list, tuple)) and child:
                c0 = str(child[0]).lower()
                if c0 not in ("and", "or", "sequence"):
                    return list(child)
        return None
    if op not in ("or", "sequence"):
        return list(subgoal)
    return None


def _sequence_atomic_phrases(goal_states) -> list:
    """Ordered natural-language phrases for each step in a ``(sequence ...)`` goal."""
    if not goal_states or goal_states[0][0] != "sequence":
        return []
    phrases = []
    for subgoal in goal_states[0][1:]:
        pred = _leaf_predicate_from_subgoal(subgoal)
        if pred is not None:
            phrases.append(_predicate_to_phrase(pred))
    return phrases


def _build_flat_oracle_prompt(cfg, env, task_description: str, goal_states):
    """Oracle prompt for flat ``(and ...)`` goals via per-predicate sim evaluation."""
    done, todo = [], []
    for state in goal_states:
        try:
            satisfied = bool(env.env._eval_predicate(state))
        except Exception:
            satisfied = False
        phrase = _predicate_to_phrase(state)
        (done if satisfied else todo).append(phrase)

    n_total = len(goal_states)
    n_done = len(done)

    if cfg.progress_mode == "next":
        if not todo:
            return task_description, n_done, n_total
        return todo[0], n_done, n_total

    if cfg.progress_mode == "narrow":
        remaining = _join_phrases(todo)
        if not remaining:
            return task_description, n_done, n_total
        return remaining, n_done, n_total

    # append: lead with the next imperative; add done context in parentheses only.
    # Avoid prepending the full task + "Progress:/Next:" meta (OOD for OpenVLA-OFT).
    if todo:
        lead = todo[0]
        if done:
            return f"{lead} (finished {_join_phrases(done)})", n_done, n_total
        return lead, n_done, n_total
    return task_description, n_done, n_total


def build_bddl_plan(goal_states, n_total: int) -> list:
    """Ordered subgoal list from BDDL — same phrases oracle uses for counting."""
    phrases = _sequence_atomic_phrases(goal_states)
    if not phrases or n_total <= 0:
        return []
    if len(phrases) == n_total:
        return list(phrases)
    if len(phrases) == 1:
        return [phrases[0]] * n_total
    if len(set(phrases)) == 1:
        return [phrases[0]] * n_total
    if len(phrases) >= n_total:
        return list(phrases[:n_total])
    return list(phrases)


def build_sequence_inject(
    cfg,
    goal_states,
    n_done: int,
    n_total: int,
    task_description: str,
    inject_mode: Optional[str] = None,
    for_vlm: bool = False,
):
    """Build inject prompt for LIBERO-Mem ``(sequence ...)`` goals.

    Shared by oracle (sim ``n_done``) and VLM critic (vision ``n_done``).
    Returns (prompt_instruction, n_done, n_total).

    When ``for_vlm=True``, avoid injecting full ``task_description`` on
    apparent completion — VLM false-done would OOD-conflict the policy prompt.
    """
    mode = inject_mode or cfg.progress_mode
    phrases = _sequence_atomic_phrases(goal_states)
    n_done = max(0, min(int(n_done), n_total)) if n_total else 0

    if n_total <= 0:
        return task_description, n_done, n_total
    if n_done >= n_total:
        if for_vlm and phrases:
            all_same = len(set(phrases)) == 1
            if all_same:
                return phrases[0], n_done, n_total
            return phrases[-1], n_done, n_total
        return task_description, n_done, n_total

    remaining = n_total - n_done
    all_same = len(phrases) > 0 and len(set(phrases)) == 1
    remaining_phrases = phrases[n_done:] if phrases else []
    next_phrase = (
        phrases[0]
        if all_same
        else (remaining_phrases[0] if remaining_phrases else task_description)
    )

    if mode == "next":
        if all_same and remaining > 1:
            return f"{next_phrase} ({n_done} of {n_total} done)", n_done, n_total
        return next_phrase, n_done, n_total

    if mode == "narrow":
        if all_same:
            if remaining == 1:
                return phrases[0], n_done, n_total
            return f"{phrases[0]} ({remaining} more times)", n_done, n_total
        narrow = _join_phrases(remaining_phrases)
        return narrow if narrow else task_description, n_done, n_total

    # append v2: single atomic imperative + LIBERO-style parenthetical progress.
    if all_same:
        if n_total == 1:
            return next_phrase, n_done, n_total
        if n_done == 0:
            return f"{next_phrase} (repeat {n_total} times)", n_done, n_total
        return f"{next_phrase} ({n_done} of {n_total} done)", n_done, n_total
    done_list = phrases[:n_done]
    if done_list and remaining_phrases:
        return f"{remaining_phrases[0]} (after {_join_phrases(done_list)})", n_done, n_total
    if remaining_phrases:
        return remaining_phrases[0], n_done, n_total
    return task_description, n_done, n_total


def _build_sequence_oracle_prompt(cfg, env, task_description: str, goal_states):
    """Oracle prompt for LIBERO-Mem ``(sequence ...)`` goals.

    Progress (m/N) comes from native subgoal bookkeeping — the same source as
    tiered AP / SR (``_seq_progress``). Flat ``_eval_predicate`` over identical
    repeated predicates cannot distinguish 1-of-N vs N-of-N for counting tasks.
    """
    n_done, n_total = _seq_progress(env)
    return build_sequence_inject(cfg, goal_states, n_done, n_total, task_description)


def _build_or_oracle_prompt(cfg, env, task_description: str, goal_states):
    """Oracle prompt for ``(or ...)`` goals: bookkeeping m/N + full task text."""
    n_done, n_total = _seq_progress(env)
    if n_done >= n_total:
        return task_description, n_done, n_total

    remaining = n_total - n_done
    if cfg.progress_mode == "next":
        return f"{task_description} ({n_done} of {n_total} done)", n_done, n_total
    if cfg.progress_mode == "narrow":
        return f"{task_description} ({remaining} steps remaining)", n_done, n_total
    return (
        f"{task_description} ({n_done} of {n_total} done)",
        n_done,
        n_total,
    )


def build_progress_instruction(cfg: GenerateConfig, env, task_description: str, goal_states):
    """Build the language prompt with oracle progress information.

    Flat ``(and ...)`` goals: per-predicate ``_eval_predicate`` (legacy path).
    LIBERO-Mem ``(sequence ...)`` / ``(or ...)``: native subgoal bookkeeping
    via ``_seq_progress`` (required for counting / repeated predicates).

    Returns (prompt_instruction, n_done, n_total).
    """
    if not goal_states:
        return task_description, 0, 0

    if _is_sequence_goal(goal_states):
        op = goal_states[0][0]
        if op == "sequence":
            return _build_sequence_oracle_prompt(cfg, env, task_description, goal_states)
        if op == "or":
            return _build_or_oracle_prompt(cfg, env, task_description, goal_states)

    return _build_flat_oracle_prompt(cfg, env, task_description, goal_states)


# ---------------------------------------------------------------------------
# Alternative B (real): VLM critic HTTP client (stdlib only, no extra deps)
# ---------------------------------------------------------------------------

def _encode_image_b64(img) -> str:
    """Encode an HxWx3 uint8 numpy image as base64 PNG."""
    from PIL import Image as _PILImage

    buf = io.BytesIO()
    _PILImage.fromarray(np.asarray(img).astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _vlm_post(cfg: GenerateConfig, endpoint: str, payload: dict):
    """POST JSON to the VLM critic server; return parsed dict or None on failure."""
    url = cfg.vlm_server_url.rstrip("/") + endpoint
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=cfg.vlm_timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return {"_error": str(e)}


def vlm_plan(cfg: GenerateConfig, task_description: str, img):
    """Ask the VLM server to decompose the task into ordered subgoals."""
    payload = {"task": task_description}
    if cfg.vlm_plan_source == "scene":
        payload["image_b64"] = _encode_image_b64(img)
    resp = _vlm_post(cfg, "/plan", payload)
    if not resp or "_error" in resp:
        return [], resp.get("_error", "no response") if resp else "no response"
    return resp.get("plan", []), resp.get("raw", "")


def vlm_track(cfg: GenerateConfig, plan, img, ref_img=None, task_description: str = "", n_total: int = 0):
    """Ask the VLM server for completed repetition count ``k`` (n_done estimator)."""
    payload = {
        "plan": plan,
        "image_b64": _encode_image_b64(img),
        "n_total": n_total or len(plan),
    }
    if task_description:
        payload["task"] = task_description
    if ref_img is not None:
        payload["ref_image_b64"] = _encode_image_b64(ref_img)
    resp = _vlm_post(cfg, "/track", payload)
    if not resp or "_error" in resp:
        return None
    return resp


def vlm_parse_repetitions(tr, n_total: int) -> int:
    """Parse VLM track response to repetition count k (0..n_total)."""
    if not tr or n_total <= 0:
        return 0
    if "k" in tr and tr["k"] is not None:
        try:
            return max(0, min(int(tr["k"]), n_total))
        except Exception:
            pass
    return vlm_done_to_prefix(tr.get("done"), n_total)


def vlm_apply_monotonic_k(
    k_raw: int,
    k_prev: int,
    n_total: int,
    *,
    bootstrap_zero: bool = False,
    max_jump: int = 1,
) -> int:
    """Episode-local guards: bootstrap, non-decreasing, bounded per-step jump."""
    k = max(0, min(int(k_raw), n_total))
    if bootstrap_zero:
        return 0
    k = max(k_prev, k)
    if max_jump > 0 and k > k_prev + max_jump:
        k = k_prev + max_jump
    return k


def vlm_done_to_prefix(done_raw, n_total: int) -> int:
    """Map VLM ``done`` indices to monotonic prefix length (oracle-compatible n_done)."""
    if n_total <= 0:
        return 0
    done_set = set()
    for x in done_raw or []:
        try:
            i = int(x)
            if 1 <= i <= n_total:
                done_set.add(i)
        except Exception:
            pass
    k = 0
    for i in range(1, n_total + 1):
        if i in done_set:
            k = i
        else:
            break
    return k


def _summarize_vlm_tracking(records: list) -> dict:
    """Aggregate per-episode VLM vs sim tracking metrics."""
    empty = {
        "n_track_calls": 0,
        "prefix_exact_match_rate": 0.0,
        "prompt_match_rate": 0.0,
        "mean_abs_done_error": 0.0,
        "false_done_rate": 0.0,
        "false_not_done_rate": 0.0,
        "k_max": 0,
        "sim_max": 0,
        "n_sim_positive": 0,
        "false_not_done_when_sim_pos_rate": 0.0,
    }
    if not records:
        return empty
    n = len(records)
    prefix_hits = sum(1 for r in records if r["prefix_match"])
    prompt_hits = sum(1 for r in records if r["prompt_match"])
    abs_err = sum(abs(r["vlm_prefix_k"] - r["sim_done"]) for r in records)
    false_done = sum(1 for r in records if r["vlm_prefix_k"] > r["sim_done"])
    false_not_done = sum(1 for r in records if r["vlm_prefix_k"] < r["sim_done"])
    sim_pos = [r for r in records if r["sim_done"] >= 1]
    fn_when_pos = sum(1 for r in sim_pos if r["vlm_prefix_k"] < r["sim_done"])
    return {
        "n_track_calls": n,
        "prefix_exact_match_rate": prefix_hits / n,
        "prompt_match_rate": prompt_hits / n,
        "mean_abs_done_error": abs_err / n,
        "false_done_rate": false_done / n,
        "false_not_done_rate": false_not_done / n,
        "k_max": max(r["vlm_prefix_k"] for r in records),
        "sim_max": max(r["sim_done"] for r in records),
        "n_sim_positive": len(sim_pos),
        "false_not_done_when_sim_pos_rate": (
            fn_when_pos / len(sim_pos) if sim_pos else 0.0
        ),
    }


def _normalize_step(step: str) -> str:
    """Light normalization to keep injected text close to LIBERO instruction style."""
    s = str(step).strip().strip('"').strip()
    s = re.sub(r"^\s*\d+[.)]\s*", "", s)  # drop leading numbering if present
    s = s.rstrip(".")
    return s.lower()


def run_episode(
    cfg: GenerateConfig,
    env,
    task_description: str,
    model,
    resize_size,
    processor=None,
    action_head=None,
    proprio_projector=None,
    noisy_action_projector=None,
    initial_state=None,
    log_file=None,
):
    """Run a single episode in the environment."""
    # Reset environment
    env.reset()

    # Set initial state if provided
    if initial_state is not None:
        obs = env.set_init_state(initial_state)
    else:
        obs = env.get_observation()

    # LIBERO-Mem sequence/or goals need their subgoal bookkeeping reset once the
    # initial state is loaded (mirrors the benchmark authors' eval). For flat
    # `(and ...)` goals this is a no-op (method absent).
    goal_states_for_reset = _get_goal_states(env)
    is_seq_goal = _is_sequence_goal(goal_states_for_reset)
    if is_seq_goal:
        _seq_reset_progress(env)

    # Initialize action queue
    if cfg.num_open_loop_steps != NUM_ACTIONS_CHUNK:
        print(f"WARNING: cfg.num_open_loop_steps ({cfg.num_open_loop_steps}) does not match the NUM_ACTIONS_CHUNK "
              f"({NUM_ACTIONS_CHUNK}) constant defined in prismatic.vla.constants! For best performance (in terms of "
               "both speed and success rate), we recommend executing the full action chunk.")
    action_queue = deque(maxlen=cfg.num_open_loop_steps)
    action_history = deque(maxlen=cfg.action_history_len)

    # Setup
    t = 0
    replay_images = []
    max_steps = TASK_MAX_STEPS[cfg.task_suite_name]
    memory_log_count = 0
    progress_log_count = 0
    # Always fetch goal predicates so we can measure Average Progress (AP),
    # not just for the progress-memory condition.
    goal_states = _get_goal_states(env)
    # n_total is structure-aware: #predicates for flat goals, sequence length
    # for LIBERO-Mem (sequence)/(or) goals.
    n_total_goals = count_goal_satisfied(env, goal_states)[1] if goal_states else 0
    max_satisfied = 0

    # VLM critic state (Qwen = n_done estimator; code builds inject like oracle)
    vlm_plan_steps = None
    vlm_ref_img = None
    vlm_n_done = 0
    vlm_cached_prompt = None
    vlm_requery_count = 0
    vlm_log_count = 0
    vlm_track_records = []

    # Oracle progress cache (progress_refresh_every > 0 → oracle@5)
    progress_requery_count = 0
    progress_cached_prompt = task_description
    progress_cached_n_done = 0
    progress_cached_n_total = n_total_goals

    # Run episode
    success = False
    try:
        while t < max_steps + cfg.num_steps_wait:
            # Do nothing for the first few timesteps to let objects stabilize
            if t < cfg.num_steps_wait:
                obs, reward, done, info = env.step(get_libero_dummy_action(cfg.model_family))
                t += 1
                continue

            # Prepare observation
            observation, img = prepare_observation(obs, resize_size)
            replay_images.append(img)

            # If action queue is empty, requery model
            if len(action_queue) == 0:
                # Track Average Progress for flat `(and ...)` goals: max fraction
                # of goal predicates met. Sequence/or goals (LIBERO-Mem) advance
                # their native bookkeeping per step below instead.
                if n_total_goals and not is_seq_goal:
                    n_sat, _ = count_goal_satisfied(env, goal_states)
                    if n_sat > max_satisfied:
                        max_satisfied = n_sat

                prompt_instruction = task_description
                if cfg.use_vlm_critic:
                    plan_n_total = n_total_goals
                    if vlm_plan_steps is None:
                        if cfg.vlm_plan_source == "bddl":
                            vlm_plan_steps = build_bddl_plan(goal_states, plan_n_total)
                        else:
                            vlm_plan_steps, plan_raw = vlm_plan(cfg, task_description, img)
                        if vlm_log_count < cfg.vlm_log_queries:
                            log_message(
                                f"[VLMplan] source={cfg.vlm_plan_source} step={t} "
                                f"n_steps={len(vlm_plan_steps)} plan={vlm_plan_steps}",
                                log_file,
                            )
                            vlm_log_count += 1
                        if vlm_plan_steps:
                            vlm_ref_img = np.asarray(img).copy()
                            vlm_n_done = 0
                            vlm_cached_prompt, _, _ = build_sequence_inject(
                                cfg,
                                goal_states,
                                vlm_n_done,
                                len(vlm_plan_steps),
                                task_description,
                                cfg.vlm_inject_mode,
                                for_vlm=True,
                            )

                    if vlm_plan_steps and (vlm_requery_count % max(cfg.vlm_track_every, 1) == 0):
                        tr = vlm_track(
                            cfg,
                            vlm_plan_steps,
                            img,
                            ref_img=vlm_ref_img,
                            task_description=task_description,
                            n_total=len(vlm_plan_steps),
                        )
                        if tr is not None:
                            k_raw = vlm_parse_repetitions(tr, len(vlm_plan_steps))
                            bootstrap = (
                                cfg.vlm_track_bootstrap_zero and vlm_requery_count == 0
                            )
                            vlm_n_done = vlm_apply_monotonic_k(
                                k_raw,
                                vlm_n_done,
                                len(vlm_plan_steps),
                                bootstrap_zero=bootstrap,
                                max_jump=cfg.vlm_track_max_jump,
                            )
                            vlm_cached_prompt, _, _ = build_sequence_inject(
                                cfg,
                                goal_states,
                                vlm_n_done,
                                len(vlm_plan_steps),
                                task_description,
                                cfg.vlm_inject_mode,
                                for_vlm=True,
                            )
                            sim_n_done, sim_n_total = _seq_progress(env) if is_seq_goal else count_goal_satisfied(
                                env, goal_states
                            )
                            inject_sim, _, _ = build_sequence_inject(
                                cfg,
                                goal_states,
                                sim_n_done,
                                len(vlm_plan_steps),
                                task_description,
                                cfg.vlm_inject_mode,
                            )
                            prefix_match = vlm_n_done == sim_n_done
                            prompt_match = vlm_cached_prompt == inject_sim
                            vlm_track_records.append(
                                {
                                    "step": t,
                                    "requery": vlm_requery_count,
                                    "k_raw": k_raw,
                                    "bootstrap": bootstrap,
                                    "vlm_prefix_k": vlm_n_done,
                                    "sim_done": sim_n_done,
                                    "prefix_match": prefix_match,
                                    "prompt_match": prompt_match,
                                    "done_raw": tr.get("done"),
                                    "k_json": tr.get("k"),
                                    "inject_vlm": vlm_cached_prompt,
                                    "inject_sim": inject_sim,
                                }
                            )
                            log_always = (
                                sim_n_done >= 1
                                or not prefix_match
                                or k_raw != vlm_n_done
                            )
                            if log_always or vlm_log_count < cfg.vlm_log_queries:
                                tag = "VLMtrack+" if log_always else "VLMtrack"
                                log_message(
                                    f"[{tag}] step={t} requery={vlm_requery_count} "
                                    f"k_raw={k_raw} k_json={tr.get('k')} bootstrap={bootstrap} "
                                    f"k_applied={vlm_n_done} done_raw={tr.get('done')} "
                                    f"sim_done={sim_n_done}/{sim_n_total} "
                                    f"prefix_match={prefix_match} prompt_match={prompt_match} "
                                    f"inject={vlm_cached_prompt!r}",
                                    log_file,
                                )
                                if not log_always:
                                    vlm_log_count += 1

                    vlm_requery_count += 1
                    if vlm_cached_prompt:
                        prompt_instruction = vlm_cached_prompt
                elif cfg.use_progress_memory:
                    refresh_every = cfg.progress_refresh_every
                    do_refresh = refresh_every == 0 or (
                        progress_requery_count % max(refresh_every, 1) == 0
                    )
                    if do_refresh:
                        prompt_instruction, n_done, n_total = build_progress_instruction(
                            cfg, env, task_description, goal_states
                        )
                        progress_cached_prompt = prompt_instruction
                        progress_cached_n_done = n_done
                        progress_cached_n_total = n_total
                    else:
                        prompt_instruction = progress_cached_prompt
                        n_done = progress_cached_n_done
                        n_total = progress_cached_n_total
                    progress_requery_count += 1
                    if progress_log_count < cfg.progress_log_queries:
                        log_message(
                            f"[Inject] source=oracle refresh={do_refresh} "
                            f"requery={progress_requery_count - 1} step={t} "
                            f"mode={cfg.progress_mode} done={n_done}/{n_total} "
                            f"prompt={prompt_instruction!r}",
                            log_file,
                        )
                        progress_log_count += 1
                elif cfg.use_action_history_memory:
                    history_prompt = build_action_history_prompt(cfg, action_history)
                    if history_prompt:
                        prompt_instruction = f"{task_description}\n{history_prompt}"
                        if memory_log_count < cfg.action_history_log_queries:
                            log_message(
                                f"[MemoryPrompt] step={t} mode={cfg.action_history_mode} "
                                f"history_len={len(action_history)} prompt_chars={len(prompt_instruction)}",
                                log_file,
                            )
                            memory_log_count += 1

                # Query model to get action
                actions = get_action(
                    cfg,
                    model,
                    observation,
                    prompt_instruction,
                    processor=processor,
                    action_head=action_head,
                    proprio_projector=proprio_projector,
                    noisy_action_projector=noisy_action_projector,
                    use_film=cfg.use_film,
                )
                action_queue.extend(actions)

            # Get action from queue
            action = action_queue.popleft()

            # Process action
            action = process_action(action, cfg.model_family)
            action_history.append(np.asarray(action, dtype=float).copy())

            # LIBERO-Mem sequence goals: drive the env's subgoal timers every
            # step (inc=True) so progress accumulates and full success latches.
            # Must run before env.step() (which only does inc=False), matching
            # the benchmark authors' eval.
            if is_seq_goal:
                if _seq_step_success(env):
                    success = True
                    break
                n_sat, _ = _seq_progress(env)
                if n_sat > max_satisfied:
                    max_satisfied = n_sat

            # Execute action in environment
            obs, reward, done, info = env.step(action.tolist())
            if done:
                success = True
                break
            t += 1

    except Exception as e:
        log_message(f"Episode error: {e}", log_file)

    if cfg.use_vlm_critic and vlm_track_records:
        ts = _summarize_vlm_tracking(vlm_track_records)
        log_message(
            f"[TrackingSummary] n_track_calls={ts['n_track_calls']} "
            f"prefix_exact={ts['prefix_exact_match_rate']:.3f} "
            f"prompt_match={ts['prompt_match_rate']:.3f} "
            f"mean_abs_error={ts['mean_abs_done_error']:.3f} "
            f"false_done={ts['false_done_rate']:.3f} "
            f"false_not_done={ts['false_not_done_rate']:.3f}",
            log_file,
        )
        log_message(
            f"[TrackingDiag] k_max={ts['k_max']} sim_max={ts['sim_max']} "
            f"n_sim_positive={ts['n_sim_positive']} "
            f"fn_when_sim_pos={ts['false_not_done_when_sim_pos_rate']:.3f}",
            log_file,
        )

    # Finalize Average Progress (AP).
    # - Sequence/or goals (LIBERO-Mem): tiered success = 1.0 if fully complete,
    #   else #satisfied_subgoals / goal_sequence_len (proposal §7).
    # - Flat `(and ...)` goals: success implies all predicates satisfied.
    if is_seq_goal:
        seq_done, seq_len = _seq_progress(env)
        max_satisfied = max(max_satisfied, seq_done)
        # Diagnostic: surface the env's internal sequence bookkeeping so we can
        # tell instrumentation failure (timers stuck at 0) from policy failure
        # (timers move but never complete a subgoal).
        _prob = getattr(env, "env", env)
        log_message(
            f"[SeqDiag] success={success} satisfied={max_satisfied}/{seq_len} "
            f"live_time={getattr(_prob, '_sub_goal_live_time', '?')} "
            f"nonlive_time={getattr(_prob, '_sub_goal_nonlive_time', '?')} "
            f"overshot={getattr(_prob, '_overshot', '?')}",
            log_file,
        )
        if success:
            avg_progress = 1.0
        else:
            avg_progress = (max_satisfied / seq_len) if seq_len else 0.0
            if _seq_overshot(env):
                log_message(
                    f"[FailMode] overshoot: completed sequence then disturbed final "
                    f"subgoal (satisfied={max_satisfied}/{seq_len})",
                    log_file,
                )
    else:
        if success:
            max_satisfied = n_total_goals
        avg_progress = (max_satisfied / n_total_goals) if n_total_goals else (1.0 if success else 0.0)

    return success, replay_images, avg_progress


def run_task(
    cfg: GenerateConfig,
    task_suite,
    task_id: int,
    model,
    resize_size,
    processor=None,
    action_head=None,
    proprio_projector=None,
    noisy_action_projector=None,
    total_episodes=0,
    total_successes=0,
    total_progress=0.0,
    log_file=None,
):
    """Run evaluation for a single task."""
    # Get task
    task = task_suite.get_task(task_id)

    # Get initial states
    initial_states, all_initial_states = load_initial_states(cfg, task_suite, task_id, log_file)

    # Initialize environment and get task description. Set the robosuite horizon
    # to cover our full step budget (+ stabilization wait + margin) so the env
    # does not internally terminate before max_steps (see get_libero_env docs).
    env_horizon = TASK_MAX_STEPS[cfg.task_suite_name] + cfg.num_steps_wait + 100
    env, task_description = get_libero_env(
        task, cfg.model_family, resolution=cfg.env_img_res, horizon=env_horizon
    )

    # LIBERO-Mem/Relation filenames embed the task index (e.g.
    # "KITCHEN_SCENE1_3_lift_the_bowl..."), and the benchmark's language grabber
    # leaks that leading index into `task.language` ("3 lift the bowl..."). That
    # spurious leading number is OOD for the policy prompt; strip it (the
    # trailing count like "3 times" is preserved).
    if cfg.task_suite_name in (TaskSuite.LIBERO_MEM.value, TaskSuite.LIBERO_RELATION.value):
        cleaned = re.sub(r"^\s*\d+\s+", "", task_description)
        if cleaned != task_description:
            log_message(f"Cleaned task description: {task_description!r} -> {cleaned!r}", log_file)
            task_description = cleaned

    # Start episodes
    task_episodes, task_successes = 0, 0
    task_progress = 0.0
    for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task)):
        log_message(f"\nTask: {task_description}", log_file)

        # Handle initial state
        if cfg.initial_states_path == "DEFAULT":
            # Use default initial state
            initial_state = initial_states[episode_idx]
        else:
            # Get keys for fetching initial episode state from JSON
            initial_states_task_key = task_description.replace(" ", "_")
            episode_key = f"demo_{episode_idx}"

            # Skip episode if expert demonstration failed to complete the task
            if not all_initial_states[initial_states_task_key][episode_key]["success"]:
                log_message(f"Skipping task {task_id} episode {episode_idx} due to failed expert demo!", log_file)
                continue

            # Get initial state
            initial_state = np.array(all_initial_states[initial_states_task_key][episode_key]["initial_state"])

        log_message(f"Starting episode {task_episodes + 1}...", log_file)

        # Run episode
        success, replay_images, avg_progress = run_episode(
            cfg,
            env,
            task_description,
            model,
            resize_size,
            processor,
            action_head,
            proprio_projector,
            noisy_action_projector,
            initial_state,
            log_file,
        )

        # Update counters
        task_episodes += 1
        total_episodes += 1
        task_progress += avg_progress
        total_progress += avg_progress
        if success:
            task_successes += 1
            total_successes += 1

        # Save replay video
        save_rollout_video(
            replay_images,
            total_episodes,
            success=success,
            task_description=task_description,
            log_file=log_file,
            run_id_note=cfg.run_id_note,
        )

        # Log results
        log_message(f"Success: {success}", log_file)
        log_message(f"Progress: {avg_progress:.4f}", log_file)
        log_message(f"# episodes completed so far: {total_episodes}", log_file)
        log_message(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)", log_file)

    # Log task results
    task_success_rate = float(task_successes) / float(task_episodes) if task_episodes > 0 else 0
    total_success_rate = float(total_successes) / float(total_episodes) if total_episodes > 0 else 0
    task_avg_progress = task_progress / float(task_episodes) if task_episodes > 0 else 0
    total_avg_progress = total_progress / float(total_episodes) if total_episodes > 0 else 0

    log_message(f"Current task success rate: {task_success_rate}", log_file)
    log_message(f"Current task avg progress: {task_avg_progress:.4f}", log_file)
    log_message(f"Current total success rate: {total_success_rate}", log_file)
    log_message(f"Current total avg progress: {total_avg_progress:.4f}", log_file)

    # Log to wandb if enabled
    if cfg.use_wandb:
        wandb.log(
            {
                f"success_rate/{task_description}": task_success_rate,
                f"num_episodes/{task_description}": task_episodes,
            }
        )

    return total_episodes, total_successes, total_progress


@draccus.wrap()
def eval_libero(cfg: GenerateConfig) -> float:
    """Main function to evaluate a trained policy on LIBERO benchmark tasks."""
    # Validate configuration
    validate_config(cfg)

    # Set random seed
    set_seed_everywhere(cfg.seed)

    # Initialize model and components
    model, action_head, proprio_projector, noisy_action_projector, processor = initialize_model(cfg)

    # Get expected image dimensions
    resize_size = get_image_resize_size(cfg)

    # Setup logging
    log_file, local_log_filepath, run_id = setup_logging(cfg)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()
    num_tasks = task_suite.n_tasks

    log_message(f"Task suite: {cfg.task_suite_name}", log_file)

    # Optionally restrict to a subset of task indices (e.g. for smoke tests).
    if cfg.task_ids.strip():
        task_id_list = [int(x) for x in cfg.task_ids.split(",") if x.strip() != ""]
        for tid in task_id_list:
            assert 0 <= tid < num_tasks, f"task_id {tid} out of range [0,{num_tasks})"
        log_message(f"Running task subset: {task_id_list}", log_file)
    else:
        task_id_list = list(range(num_tasks))

    # Start evaluation
    total_episodes, total_successes, total_progress = 0, 0, 0.0
    for task_id in tqdm.tqdm(task_id_list):
        total_episodes, total_successes, total_progress = run_task(
            cfg,
            task_suite,
            task_id,
            model,
            resize_size,
            processor,
            action_head,
            proprio_projector,
            noisy_action_projector,
            total_episodes,
            total_successes,
            total_progress,
            log_file,
        )

    # Calculate final success rate and average progress
    final_success_rate = float(total_successes) / float(total_episodes) if total_episodes > 0 else 0
    final_avg_progress = float(total_progress) / float(total_episodes) if total_episodes > 0 else 0

    # Log final results
    log_message("Final results:", log_file)
    log_message(f"Total episodes: {total_episodes}", log_file)
    log_message(f"Total successes: {total_successes}", log_file)
    log_message(f"Overall success rate: {final_success_rate:.4f} ({final_success_rate * 100:.1f}%)", log_file)
    log_message(f"Overall avg progress: {final_avg_progress:.4f} ({final_avg_progress * 100:.1f}%)", log_file)

    # Log to wandb if enabled
    if cfg.use_wandb:
        wandb.log(
            {
                "success_rate/total": final_success_rate,
                "num_episodes/total": total_episodes,
            }
        )
        wandb.save(local_log_filepath)

    # Close log file
    if log_file:
        log_file.close()

    return final_success_rate


if __name__ == "__main__":
    eval_libero()

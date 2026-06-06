#!/usr/bin/env python3
"""Copy experiment artifacts (MP4, JPG, logs) with date-free names for GitHub upload.

Original rollout names embed run timestamps:
  rollouts/2026_06_05/2026_06_05-21_35_30--openvla_oft--episode=3--success=True--task=....mp4

Renamed layout:
  results/rollouts/{condition}/ep003_success-True_{task_slug}.mp4
  results/logs/{condition}.txt
  results/figures/sim_visual_mismatch/oracle_next_ep27_frame_0000.jpg

Condition is resolved from EVAL logs when unique; otherwise from a timestamp table.
Files at 2026_06_05-21_35_31 with identical (episode, success) in both oracle@5 and
vlm_v3 logs are marked ambiguous (37 of 43 on disk).

Usage:
  python scripts/prepare_results_upload.py --dry-run
  python scripts/prepare_results_upload.py --out results
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

# LIBERO-Mem main eval: timestamp (HH_MM_SS on 2026-06-05) -> run_id_note
TIMESTAMP_TO_CONDITION: dict[str, str] = {
    "00_41_03": "baseline",
    "10_47_56": "oracle_next",
    "12_00_58": "oracle_narrow",
    "13_12_14": "oracle_append",
    "14_46_37": "oracle_append_v2_smoke",
    "14_57_34": "oracle_append_v2",
    "18_16_09": "vlm_tracking_probe",
    "19_03_25": "vlm_tracking_probe_v1",
    "19_32_17": "vlm_tracking_probe_v2",
    "20_27_25": "vlm_tracking_probe_v3",
    "21_35_30": "vlm_narrow_v1",
    # 21_35_31 shared by oracle_narrow_at5 + vlm_narrow_v3 (see manifest)
}

CONDITION_ALIASES: dict[str, str] = {
    "overnight_baseline": "baseline",
    "oracle_narrow_at5": "oracle_at5",
}

MP4_NAME_RE = re.compile(
    r"^(\d{4}_\d{2}_\d{2})-(\d{2}_\d{2}_\d{2})--(?:.+?--)?openvla_oft--"
    r"episode=(\d+)--success=(\w+)--task=(.+)\.mp4$"
)
LOG_NAME_RE = re.compile(
    r"^EVAL-libero_mem-openvla-\d{4}_\d{2}_\d{2}-\d{2}_\d{2}_\d{2}(?:--(.+))?\.txt$"
)

# Manual figure renames (source relative to --figures-dir)
FIGURE_RENAMES: dict[str, str] = {
    "ep27_frame_0.jpg": "sim_visual_mismatch/oracle_next_ep27_frame_0000.jpg",
    "ep27_frame_334.jpg": "sim_visual_mismatch/oracle_next_ep27_frame_0334.jpg",
    "ep27_frame_668.jpg": "sim_visual_mismatch/oracle_next_ep27_frame_0668.jpg",
    "ep27_frame_1002.jpg": "sim_visual_mismatch/oracle_next_ep27_frame_1002.jpg",
    "ep27_frame_1335.jpg": "sim_visual_mismatch/oracle_next_ep27_frame_1335.jpg",
    "ep27_spike_0_f56.jpg": "sim_visual_mismatch/oracle_next_ep27_spike_00_f56.jpg",
    "ep27_spike_1_f55.jpg": "sim_visual_mismatch/oracle_next_ep27_spike_01_f55.jpg",
    "ep27_spike_2_f61.jpg": "sim_visual_mismatch/oracle_next_ep27_spike_02_f61.jpg",
    "ep27_spike_3_f63.jpg": "sim_visual_mismatch/oracle_next_ep27_spike_03_f63.jpg",
    "ep27_spike_4_f62.jpg": "sim_visual_mismatch/oracle_next_ep27_spike_04_f62.jpg",
    "ep27_spike_5_f904.jpg": "sim_visual_mismatch/oracle_next_ep27_spike_05_f904.jpg",
    "ep27_spike_6_f54.jpg": "sim_visual_mismatch/oracle_next_ep27_spike_06_f54.jpg",
    "ep27_spike_7_f60.jpg": "sim_visual_mismatch/oracle_next_ep27_spike_07_f60.jpg",
}

MAIN_CONDITIONS = {
    "baseline",
    "oracle_next",
    "oracle_narrow",
    "oracle_append",
    "oracle_append_v2",
    "oracle_at5",
    "vlm_narrow_v1",
    "vlm_narrow_v3",
}


def alias(condition: str) -> str:
    return CONDITION_ALIASES.get(condition, condition)


def build_log_mapping(log_dir: Path) -> dict[str, str]:
    """Map MP4 basename -> condition when referenced by exactly one log."""
    hits: dict[str, set[str]] = defaultdict(set)
    mp4_re = re.compile(r"Saved rollout MP4 at path .+/([^/]+\.mp4)")
    for log in sorted(log_dir.glob("EVAL-libero_mem*.txt")):
        cond = log.name.split("--")[-1].replace(".txt", "") if "--" in log.name else "unknown"
        for m in mp4_re.finditer(log.read_text(errors="replace")):
            hits[m.group(1)].add(alias(cond))
    return {k: next(iter(v)) for k, v in hits.items() if len(v) == 1}


def build_collision_resolver(log_dir: Path) -> dict[tuple[int, str], str]:
    """For 21_35_31 only: map (episode, success) -> condition when unique across logs."""
    at5_log = log_dir / "EVAL-libero_mem-openvla-2026_06_05-21_35_31--oracle_narrow_at5.txt"
    v3_log = log_dir / "EVAL-libero_mem-openvla-2026_06_05-21_35_31--vlm_narrow_v3.txt"
    if not at5_log.exists() or not v3_log.exists():
        return {}

    def pairs(path: Path, condition: str) -> dict[tuple[int, str], str]:
        out: dict[tuple[int, str], str] = {}
        for line in path.read_text(errors="replace").splitlines():
            if "Saved rollout" not in line:
                continue
            m = re.search(r"episode=(\d+)--success=(\w+)", line)
            if m:
                out[(int(m.group(1)), m.group(2))] = condition
        return out

    at5 = pairs(at5_log, "oracle_at5")
    v3 = pairs(v3_log, "vlm_narrow_v3")
    resolver: dict[tuple[int, str], str] = {}
    for key in set(at5) | set(v3):
        conds = {at5.get(key), v3.get(key)} - {None}
        if len(conds) == 1:
            resolver[key] = next(iter(conds))
    return resolver


def resolve_condition(
    basename: str,
    log_map: dict[str, str],
    collision_resolver: dict[tuple[int, str], str],
) -> tuple[str, str]:
    """Return (condition, resolution_method)."""
    if basename in log_map:
        return log_map[basename], "log_unique"

    m = MP4_NAME_RE.match(basename)
    if not m:
        return "unknown", "unparsed"

    _date, time_part, ep_s, success, _task = m.groups()
    episode = int(ep_s)

    if time_part == "21_35_31":
        key = (episode, success)
        if key in collision_resolver:
            return collision_resolver[key], "collision_ep_success"
        return "ambiguous_ts213531", "timestamp_collision"

    if time_part in TIMESTAMP_TO_CONDITION:
        return TIMESTAMP_TO_CONDITION[time_part], "timestamp_table"

    return "unknown", "unmapped"


def rollout_dest_name(condition: str, episode: int, success: str, task_slug: str) -> str:
    return f"ep{episode:03d}_success-{success}_{task_slug}.mp4"


def prepare_rollouts(
    rollout_root: Path,
    log_dir: Path,
    out_dir: Path,
    *,
    main_only: bool,
    exclude_ambiguous: bool,
    dry_run: bool,
) -> list[dict]:
    log_map = build_log_mapping(log_dir)
    collision_resolver = build_collision_resolver(log_dir)
    manifest: list[dict] = []
    seen_dest: dict[str, str] = {}

    for mp4 in sorted(rollout_root.rglob("*.mp4")):
        m = MP4_NAME_RE.match(mp4.name)
        if not m:
            continue
        _date, _time, ep_s, success, task = m.groups()
        episode = int(ep_s)
        condition, method = resolve_condition(mp4.name, log_map, collision_resolver)
        if exclude_ambiguous and (
            condition.startswith("ambiguous") or method == "timestamp_collision"
        ):
            continue
        if main_only and condition not in MAIN_CONDITIONS:
            continue

        dest_name = rollout_dest_name(condition, episode, success, task)
        rel_dest = Path("rollouts") / condition / dest_name
        dest = out_dir / rel_dest

        entry = {
            "src": str(mp4),
            "dest": str(rel_dest),
            "condition": condition,
            "episode": episode,
            "success": success,
            "resolution": method,
        }
        if str(rel_dest) in seen_dest:
            entry["warning"] = f"dest collision with {seen_dest[str(rel_dest)]}"
        seen_dest[str(rel_dest)] = mp4.name
        manifest.append(entry)

        if not dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mp4, dest)

    return manifest


def prepare_logs(log_dir: Path, out_dir: Path, *, main_only: bool, dry_run: bool) -> list[dict]:
    manifest: list[dict] = []
    for log in sorted(log_dir.glob("EVAL-libero_mem*.txt")):
        m = LOG_NAME_RE.match(log.name)
        if not m:
            continue
        raw_cond = m.group(1) or "unknown"
        condition = alias(raw_cond)
        if main_only and condition not in MAIN_CONDITIONS:
            continue
        rel_dest = Path("logs") / f"{condition}.txt"
        dest = out_dir / rel_dest
        manifest.append({"src": str(log), "dest": str(rel_dest), "condition": condition})
        if not dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(log, dest)
    return manifest


def prepare_figures(figures_dir: Path, out_dir: Path, *, dry_run: bool) -> list[dict]:
    manifest: list[dict] = []
    for src_name, rel_dest in FIGURE_RENAMES.items():
        src = figures_dir / src_name
        if not src.exists():
            continue
        dest = out_dir / "figures" / rel_dest
        manifest.append({"src": str(src), "dest": str(Path("figures") / rel_dest)})
        if not dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rollout-root",
        type=Path,
        default=Path("openvla-oft/rollouts"),
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("openvla-oft/experiments/logs"),
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("."),
        help="Directory containing ep27_*.jpg",
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument(
        "--main-only",
        action="store_true",
        default=True,
        help="Only LIBERO-Mem main eval conditions (default: on)",
    )
    parser.add_argument("--all", dest="main_only", action="store_false")
    parser.add_argument(
        "--exclude-ambiguous",
        action="store_true",
        default=True,
        help="Skip 21_35_31 timestamp-collision rollouts (default: on)",
    )
    parser.add_argument("--include-ambiguous", dest="exclude_ambiguous", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rollout_manifest = prepare_rollouts(
        args.rollout_root,
        args.log_dir,
        args.out,
        main_only=args.main_only,
        exclude_ambiguous=args.exclude_ambiguous,
        dry_run=args.dry_run,
    )
    log_manifest = prepare_logs(args.log_dir, args.out, main_only=args.main_only, dry_run=args.dry_run)
    figure_manifest = prepare_figures(args.figures_dir, args.out, dry_run=args.dry_run)

    summary = {
        "rollouts": len(rollout_manifest),
        "logs": len(log_manifest),
        "figures": len(figure_manifest),
        "ambiguous_rollouts": sum(
            1 for e in rollout_manifest if e.get("resolution") == "timestamp_collision"
        ),
        "collision_resolved_rollouts": sum(
            1 for e in rollout_manifest if e.get("resolution") == "collision_ep_success"
        ),
        "rollout_entries": rollout_manifest,
        "log_entries": log_manifest,
        "figure_entries": figure_manifest,
    }

    print(json.dumps({k: v for k, v in summary.items() if k.endswith("_entries") is False}, indent=2))

    if not args.dry_run:
        manifest_path = args.out / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()

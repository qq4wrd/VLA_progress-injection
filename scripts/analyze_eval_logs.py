#!/usr/bin/env python3
"""Parse LIBERO-Mem eval logs: SeqDiag failure modes + VLM TrackingSummary."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

MAX_STEPS = 1500
NONLIVE_SKILL_THRESH = 1400  # nonlive ≈ full horizon with satisfied=0

SEQDIAG_RE = re.compile(
    r"\[SeqDiag\] success=(\w+) satisfied=(\d+)/(\d+) "
    r"live_time=(\d+) nonlive_time=(\d+) overshot=(\w+)"
)
TRACKING_SUMMARY_RE = re.compile(
    r"\[TrackingSummary\] n_track_calls=(\d+) prefix_exact=([\d.]+) "
    r"prompt_match=([\d.]+) mean_abs_error=([\d.]+) "
    r"false_done=([\d.]+) false_not_done=([\d.]+)"
)
TASK_RE = re.compile(r"^Task: (.+)$")
PROGRESS_RE = re.compile(r"^Progress: ([\d.]+)$")
SUCCESS_RE = re.compile(r"^Success: (\w+)$")

# task_id (0-based) from cleaned task description
TASK_ID_RULES: list[tuple[int, re.Pattern[str], int]] = [
    (0, re.compile(r"bowl.*place it back on the plate$"), 1),
    (1, re.compile(r"bottle.*plate$"), 1),
    (2, re.compile(r"bowl.*3 times$"), 3),
    (3, re.compile(r"bottle.*3 times$"), 3),
    (4, re.compile(r"bowl.*5 times$"), 5),
    (5, re.compile(r"bowl.*7 times$"), 7),
]

BOWL_IDS = {0, 2, 4, 5}


def infer_task_id(description: str) -> tuple[Optional[int], int]:
    desc = description.strip().lower()
    for tid, pat, goal_len in TASK_ID_RULES:
        if pat.search(desc):
            return tid, goal_len
    return None, 1


def classify_failure(
    success: bool,
    satisfied: int,
    goal_len: int,
    live_time: int,
    nonlive_time: int,
    overshot: bool,
) -> str:
    if success:
        return "success"
    if overshot:
        return "overshoot"
    if satisfied == 0:
        if nonlive_time >= NONLIVE_SKILL_THRESH:
            return "skill-fail"
        return "skill-fail"
    if 0 < satisfied < goal_len:
        # early-stop: made ≥1 toggle but stopped manipulating early
        if live_time < 400:
            return "early-stop"
        return "partial"
    return "other"


@dataclass
class Episode:
    ep_idx: int
    task_id: Optional[int]
    task_description: str
    goal_len: int
    success: bool
    progress: float
    satisfied: int
    live_time: int
    nonlive_time: int
    overshot: bool
    failure_mode: str
    tracking: Optional[dict] = None


@dataclass
class LogSummary:
    path: str
    condition: str
    episodes: list[Episode] = field(default_factory=list)
    sr: float = 0.0
    ap: float = 0.0
    failure_counts: dict = field(default_factory=dict)
    failure_by_task: dict = field(default_factory=dict)
    tracking_agg: Optional[dict] = None


def condition_from_path(path: Path) -> str:
    name = path.name
    if "--" in name:
        return name.split("--")[-1].replace(".txt", "")
    return name.replace(".txt", "")


def parse_log(path: Path) -> LogSummary:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    summary = LogSummary(path=str(path), condition=condition_from_path(path))

    current_task: Optional[str] = None
    current_task_id: Optional[int] = None
    current_goal_len = 1
    ep_idx = 0
    pending_seqdiag: Optional[re.Match] = None
    pending_tracking: Optional[dict] = None

    def flush_episode(
        success: bool,
        progress: float,
        seq: Optional[re.Match],
        tracking: Optional[dict],
    ) -> None:
        nonlocal ep_idx
        if seq is None:
            return
        ep_idx += 1
        sat = int(seq.group(2))
        goal_len = int(seq.group(3))
        live = int(seq.group(4))
        nonlive = int(seq.group(5))
        overshot = seq.group(6).lower() == "true"
        mode = classify_failure(success, sat, goal_len, live, nonlive, overshot)
        summary.episodes.append(
            Episode(
                ep_idx=ep_idx,
                task_id=current_task_id,
                task_description=current_task or "",
                goal_len=goal_len,
                success=success,
                progress=progress,
                satisfied=sat,
                live_time=live,
                nonlive_time=nonlive,
                overshot=overshot,
                failure_mode=mode,
                tracking=tracking,
            )
        )

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        m_task = TASK_RE.match(line)
        if m_task:
            current_task = m_task.group(1)
            current_task_id, current_goal_len = infer_task_id(current_task)
            pending_tracking = None
            i += 1
            continue

        if "[TrackingSummary]" in line:
            m = TRACKING_SUMMARY_RE.search(line)
            if m:
                pending_tracking = {
                    "n_track_calls": int(m.group(1)),
                    "prefix_exact_match_rate": float(m.group(2)),
                    "prompt_match_rate": float(m.group(3)),
                    "mean_abs_done_error": float(m.group(4)),
                    "false_done_rate": float(m.group(5)),
                    "false_not_done_rate": float(m.group(6)),
                }
            i += 1
            continue

        if line.startswith("[SeqDiag]"):
            pending_seqdiag = SEQDIAG_RE.search(line)
            # Next lines: Success + Progress
            success = False
            progress = 0.0
            j = i + 1
            while j < len(lines) and j <= i + 5:
                if SUCCESS_RE.match(lines[j].strip()):
                    success = lines[j].strip().split(": ", 1)[1].lower() == "true"
                if PROGRESS_RE.match(lines[j].strip()):
                    progress = float(lines[j].strip().split(": ", 1)[1])
                j += 1
            flush_episode(success, progress, pending_seqdiag, pending_tracking)
            pending_seqdiag = None
            pending_tracking = None
            i += 1
            continue
        i += 1

    n = len(summary.episodes)
    if n:
        summary.sr = sum(e.success for e in summary.episodes) / n
        summary.ap = sum(e.progress for e in summary.episodes) / n
        summary.failure_counts = dict(Counter(e.failure_mode for e in summary.episodes))
        by_task: dict[str, Counter] = defaultdict(Counter)
        for e in summary.episodes:
            key = str(e.task_id) if e.task_id is not None else "?"
            by_task[key][e.failure_mode] += 1
        summary.failure_by_task = {k: dict(v) for k, v in sorted(by_task.items())}

        track_eps = [e for e in summary.episodes if e.tracking]
        if track_eps:
            summary.tracking_agg = {
                "n_episodes_with_tracking": len(track_eps),
                "mean_prompt_match_rate": sum(
                    e.tracking["prompt_match_rate"] for e in track_eps
                )
                / len(track_eps),
                "mean_prefix_exact_match_rate": sum(
                    e.tracking["prefix_exact_match_rate"] for e in track_eps
                )
                / len(track_eps),
                "mean_abs_done_error": sum(
                    e.tracking["mean_abs_done_error"] for e in track_eps
                )
                / len(track_eps),
                "mean_false_done_rate": sum(
                    e.tracking["false_done_rate"] for e in track_eps
                )
                / len(track_eps),
                "mean_false_not_done_rate": sum(
                    e.tracking["false_not_done_rate"] for e in track_eps
                )
                / len(track_eps),
            }
    return summary


def fmt_pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def print_failure_table(summaries: list[LogSummary], task_ids: set[int]) -> None:
    modes = ["success", "skill-fail", "early-stop", "partial", "overshoot", "other"]
    print("\n## SeqDiag failure modes (bowl ids 0,2,4,5)\n")
    header = "| condition | n | SR | AP | " + " | ".join(modes) + " |"
    print(header)
    print("|" + "---|" * (len(modes) + 4))
    for s in summaries:
        eps = [e for e in s.episodes if e.task_id in task_ids]
        if not eps:
            continue
        counts = Counter(e.failure_mode for e in eps)
        n = len(eps)
        sr = sum(e.success for e in eps) / n
        ap = sum(e.progress for e in eps) / n
        row = (
            f"| {s.condition} | {n} | {fmt_pct(sr)} | {ap:.3f} | "
            + " | ".join(str(counts.get(m, 0)) for m in modes)
            + " |"
        )
        print(row)

    print("\n### By task_id\n")
    for s in summaries:
        eps = [e for e in s.episodes if e.task_id in task_ids]
        if not eps:
            continue
        print(f"**{s.condition}**")
        by_tid: dict[int, Counter] = defaultdict(Counter)
        for e in eps:
            if e.task_id is not None:
                by_tid[e.task_id][e.failure_mode] += 1
        for tid in sorted(by_tid):
            c = by_tid[tid]
            total = sum(c.values())
            parts = ", ".join(f"{m}={c[m]}" for m in modes if c.get(m))
            print(f"  - id{tid} (n={total}): {parts}")
        print()


def print_tracking_table(summaries: list[LogSummary]) -> None:
    rows = [s for s in summaries if s.tracking_agg]
    if not rows:
        print("\n(no TrackingSummary in logs)\n")
        return
    print("\n## VLM TrackingSummary (per-episode mean)\n")
    print(
        "| condition | ep w/ track | prompt_match | prefix_exact | "
        "mean_abs_err | false_done | false_not_done |"
    )
    print("|" + "---|" * 7)
    for s in rows:
        t = s.tracking_agg
        print(
            f"| {s.condition} | {t['n_episodes_with_tracking']} | "
            f"{t['mean_prompt_match_rate']:.3f} | {t['mean_prefix_exact_match_rate']:.3f} | "
            f"{t['mean_abs_done_error']:.3f} | {t['mean_false_done_rate']:.3f} | "
            f"{t['mean_false_not_done_rate']:.3f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "logs",
        nargs="*",
        help="Eval log paths (default: full-eval logs under openvla-oft)",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("eval_log_analysis.json"),
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("experiments/logs"),
    )
    args = parser.parse_args()

    if args.logs:
        paths = [Path(p) for p in args.logs]
    else:
        patterns = [
            "*overnight_baseline*",
            "*oracle_next*",
            "*oracle_narrow.txt",
            "*oracle_narrow_at5*",
            "*vlm_narrow_v1*",
            "*vlm_narrow_v3*",
            "*vlm_tracking_probe*",
        ]
        paths = []
        for pat in patterns:
            paths.extend(sorted(args.log_dir.glob(f"EVAL-libero_mem-openvla-{pat}")))
        # dedupe
        seen = set()
        uniq = []
        for p in paths:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        paths = uniq

    summaries = [parse_log(p) for p in paths if p.is_file()]
    if not summaries:
        raise SystemExit("No log files parsed.")

    print_failure_table(summaries, BOWL_IDS)
    print_tracking_table(summaries)

    payload = {
        "max_steps": MAX_STEPS,
        "nonlive_skill_threshold": NONLIVE_SKILL_THRESH,
        "failure_mode_rules": {
            "success": "SeqDiag success=True",
            "overshoot": "overshot=True",
            "skill-fail": "satisfied=0 (incl. nonlive≈max)",
            "early-stop": "0<satisfied<goal and live_time<400",
            "partial": "0<satisfied<goal and live_time≥400",
        },
        "conditions": [
            {
                "condition": s.condition,
                "path": s.path,
                "n_episodes": len(s.episodes),
                "sr": s.sr,
                "ap": s.ap,
                "failure_counts": s.failure_counts,
                "failure_by_task": s.failure_by_task,
                "tracking_agg": s.tracking_agg,
                "episodes": [asdict(e) for e in s.episodes],
            }
            for s in summaries
        ],
    }
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out_json} ({len(summaries)} conditions)")


if __name__ == "__main__":
    main()

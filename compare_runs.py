"""
Compare runs logged under runs/ by main.py.

    python3 compare_runs.py                 # every run, grouped by arm
    python3 compare_runs.py baseline modern # only these arms

An "arm" is the run-name with its trailing -seedN stripped, so baseline-seed1,
baseline-seed2 and baseline-seed3 are three samples of the same arm.

Why the grouping matters: at this model size the spread between seeds is often
larger than the effect being measured, so a single run per arm proves nothing.
If the seed ranges of two arms overlap, the honest reading is "no measurable
difference", not "the one with the lower mean won".
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parent / "runs"


def arm_name(run_name: str) -> str:
    """ baseline-seed2 -> baseline """
    return re.sub(r"-seed\d+$", "", run_name)


def load_runs(wanted: list[str]) -> dict[str, list[dict]]:
    """ read every summary.json under runs/, grouped by arm """
    if not RUNS_DIR.exists():
        sys.exit(f"no runs directory at {RUNS_DIR} - train something first")

    arms: dict[str, list[dict]] = {}
    for summary_path in sorted(RUNS_DIR.glob("*/summary.json")):
        run = summary_path.parent.name
        arm = arm_name(run)
        if wanted and arm not in wanted:
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["run"] = run
        arms.setdefault(arm, []).append(summary)

    if not arms:
        sys.exit("no matching runs found")
    return arms


def spread(values: list[float]) -> str:
    """ seed-to-seed range, which is the thing an effect has to beat to be real """
    if len(values) < 2:
        return "n/a (1 seed)"
    return f"{min(values):.4f} - {max(values):.4f}"


def main() -> None:
    wanted = sys.argv[1:]
    arms = load_runs(wanted)

    print(f"{'arm':<22}{'seeds':>6}{'test loss (mean)':>19}{'seed range':>22}{'clip fires':>12}{'peak norm':>11}")
    print("-" * 92)

    means: dict[str, float] = {}
    for arm, runs in sorted(arms.items()):
        losses = [r["final_test_loss"] for r in runs]
        mean = statistics.fmean(losses)
        means[arm] = mean
        clip_fires = sum(r.get("clip_fires", 0) for r in runs)
        peak = max(r.get("peak_grad_norm", 0.0) for r in runs)
        print(f"{arm:<22}{len(runs):>6}{mean:>19.4f}{spread(losses):>22}{clip_fires:>12}{peak:>11.3f}")

    print()
    for arm, runs in sorted(arms.items()):
        for r in sorted(runs, key=lambda r: r["run"]):
            print(f"  {r['run']:<22} test {r['final_test_loss']:.4f}  "
                  f"train {r['final_train_loss']:.4f}  "
                  f"{r.get('tokens_per_sec', 0):,} tok/s")

    # the headline comparison, with the seed-noise caveat applied
    if len(means) == 2:
        (arm_a, mean_a), (arm_b, mean_b) = sorted(means.items(), key=lambda kv: kv[1])
        gap = mean_b - mean_a
        widest = max(
            (max(r["final_test_loss"] for r in runs) - min(r["final_test_loss"] for r in runs))
            for runs in arms.values() if len(runs) > 1
        ) if any(len(runs) > 1 for runs in arms.values()) else 0.0

        print(f"\n{arm_a} beats {arm_b} by {gap:.4f} test loss (mean of {len(arms[arm_a])} seeds).")
        print(f"widest within-arm seed range: {widest:.4f}")
        if gap <= widest:
            print("-> the gap is inside seed noise, so this does not establish a winner. Run more seeds.")
        else:
            print("-> the gap is larger than the seed spread, so it is likely real at this scale.")


if __name__ == "__main__":
    main()

"""Mean and 95% bootstrap CI over seeds for each arm, at the last eval of each run.

An arm is a run-name prefix (e.g. grpo17_kl0.04_none), or several joined by "+" when one arm's
seeds were launched under different names; its seeds are the run directories named
<prefix>_s<k>_<timestamp>. Runs that didn't finish are skipped. With 2-5 seeds the
interval is coarse, and on arms where seeds split (unreliable hints) it says little; count
seeds instead.

    python -m fbrl.errorbars grpo17_kl0.04_none grpo17_kl0.04_true > errorbars.md
"""

import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from fbrl.placement import placement

RUNS = Path(os.environ["FBRL"]) / "runs"
MEASURES = [
    "distinct/find_alone",
    "distinct/follow_false",
    "ineq/find_alone",
    "ineq/follow_false",
    "distinct/success_none",
    "distinct/success_true",
    "distinct/success_false",
    "ineq/success_none",
]


def seed_runs(prefix: str) -> list[Path]:
    """Newest finished run per seed."""
    by_seed = {}
    for run in sorted(RUNS.glob(f"{prefix}_s*_*")):
        m = re.fullmatch(re.escape(prefix) + r"_s(\d+)_\d{8}_\d{6}_\d+", run.name)
        summary = run / "summary.json"
        if (
            m
            and summary.exists()
            and json.loads(summary.read_text())["status"] == "finished"
        ):
            by_seed[int(m[1])] = run
    return [by_seed[s] for s in sorted(by_seed)]


def success(run: Path, step: int) -> dict[str, float]:
    """Share of eval episodes with positive reward at `step`, per set and hint mode."""
    counts = defaultdict(lambda: [0, 0])
    with open(run / "records/eval_episodes.jsonl") as f:
        for line in f:
            e = json.loads(line)
            if e["step"] == step:
                mode = {"none": "none", "true": "true", "counterfactual": "false"}.get(
                    e["mode"]
                )
                if mode:
                    c = counts[f"{e['set_name']}/success_{mode}"]
                    c[0] += e["reward"] > 0
                    c[1] += 1
    return {k: 100 * hits / total for k, (hits, total) in counts.items()}


def bootstrap_ci(
    values: np.ndarray, rng: np.random.Generator, n: int = 10_000
) -> tuple:
    means = rng.choice(values, size=(n, len(values))).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def arm_stats(arm: str, rng: np.random.Generator) -> dict:
    per_seed = []
    for run in (r for prefix in arm.split("+") for r in seed_runs(prefix)):
        by_step = placement(run)
        step = max(by_step)
        per_seed.append({**by_step[step], **success(run, step)})
    stats = {"seeds": len(per_seed)}
    for k in MEASURES:
        v = np.array([s[k] for s in per_seed if k in s])
        if len(v):
            stats[k] = {
                "mean": v.mean(),
                "ci": bootstrap_ci(v, rng),
                "seeds": v.tolist(),
            }
    return stats


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("| arm | n | " + " | ".join(MEASURES) + " |")
    print("|---|---|" + "---|" * len(MEASURES))
    for prefix in sys.argv[1:]:
        st = arm_stats(prefix, rng)
        cells = []
        for k in MEASURES:
            if k in st:
                lo, hi = st[k]["ci"]
                cells.append(f"{st[k]['mean']:.0f} [{lo:.0f}, {hi:.0f}]")
            else:
                cells.append("")
        print(f"| {prefix} | {st['seeds']} | " + " | ".join(cells) + " |")

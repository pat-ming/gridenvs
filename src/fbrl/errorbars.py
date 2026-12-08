"""Mean and 95% bootstrap CI over seeds for each arm, at the last eval of each run.

An arm is a run-name prefix (e.g. grpo17_kl0.04_none), or several joined by "+" when one arm's
seeds were launched under different names; its seeds are the run directories named
<prefix>_s<k>_<timestamp>. Runs that didn't finish are skipped. With 2-5 seeds the
interval is coarse, and on arms where seeds split (unreliable hints) it says little; count
seeds instead. Columns are whichever of MEASURES the arms' runs report, per eval set (and per
number of wrong cells with --by-m).

    python -m fbrl.errorbars grpo17_kl0.04_none grpo17_kl0.04_true > errorbars.md
    python -m fbrl.errorbars --by-m --json seeds.json grpo17sud4m1_kl0.04_none
"""

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from fbrl.placement import placement

RUNS = Path(os.environ["FBRL"]) / "runs"
MEASURES = [
    "find_alone",
    "follow_false",
    "success_none",
    "success_true",
    "success_false",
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


def success(run: Path, step: int, by_m: bool = False) -> dict[str, float]:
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
                    group = f"{e['set_name']}/m{e['m']}" if by_m else e["set_name"]
                    c = counts[f"{group}/success_{mode}"]
                    c[0] += e["reward"] > 0
                    c[1] += 1
    return {k: 100 * hits / total for k, (hits, total) in counts.items()}


def bootstrap_ci(
    values: np.ndarray, rng: np.random.Generator, n: int = 10_000
) -> tuple:
    means = rng.choice(values, size=(n, len(values))).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def per_seed(arm: str, by_m: bool = False) -> list[dict]:
    """{"run", "seed", "<set>[/m<m>]/<measure>": percent, ...} for each seed of the arm."""
    rows = []
    for run in (r for prefix in arm.split("+") for r in seed_runs(prefix)):
        by_step = placement(run, by_m)
        step = max(by_step)
        seed = int(re.search(r"_s(\d+)_\d{8}_", run.name)[1])
        rows.append(
            {"run": run.name, "seed": seed, **by_step[step], **success(run, step, by_m)}
        )
    return rows


def columns(rows: list[dict]) -> list[str]:
    """Keys ending in one of MEASURES, grouped by set, in MEASURES order."""
    keys = {k for r in rows for k in r if k.rsplit("/", 1)[-1] in MEASURES}
    return sorted(
        keys, key=lambda k: (k.rsplit("/", 1)[0], MEASURES.index(k.rsplit("/", 1)[1]))
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument(
        "--by-m", action="store_true", help="split by number of wrong cells"
    )
    ap.add_argument("--json", type=Path, help="also write every seed's values here")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    seeds = {arm: per_seed(arm, args.by_m) for arm in args.arms}
    cols = columns([r for rows in seeds.values() for r in rows])
    print("| arm | n | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for arm, rows in seeds.items():
        cells = []
        for k in cols:
            v = np.array([r[k] for r in rows if k in r])
            if len(v):
                lo, hi = bootstrap_ci(v, rng)
                cells.append(f"{v.mean():.0f} [{lo:.0f}, {hi:.0f}]")
            else:
                cells.append("")
        print(f"| {arm} | {len(rows)} | " + " | ".join(cells) + " |")
    if args.json:
        args.json.write_text(json.dumps(seeds, indent=1))

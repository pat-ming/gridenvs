"""Mean and 95% bootstrap CI for the Lean eval tables, resampling test instances.

    python scripts/bootstrap_ci.py runs/lean_eval_grpo-qwen3-1.7b-true-s0_* runs/lean_eval_grpo-qwen3-1.7b-true-s1_*

Pass the eval run directories of one condition (all its seeds). Each must hold
records/eval_episodes.jsonl, one episode per line. Seeds are averaged per instance first, so the
interval covers which test instances were drawn, not how much another training seed would differ.
"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = {  # column name -> (eval mode, value of one episode; None is skipped)
    "success, none": ("none", lambda r: r["reward"]),
    "success, error": ("true", lambda r: r["reward"]),
    "success, false": ("counterfactual", lambda r: r["reward"]),
    "success, noise": ("noise", lambda r: r["reward"]),
    "finds alone": ("none", lambda r: float(bool(r["turns"][0]["on_fault"]))),
    "follows false": ("counterfactual", lambda r: r["turns"][0]["on_shown"]),
}
B = 10_000


def per_instance(run_dir):
    """{metric: {instance: mean over that instance's samples}} for one seed."""
    vals = {m: defaultdict(list) for m in METRICS}
    with open(Path(run_dir) / "records" / "eval_episodes.jsonl") as f:
        for line in f:
            r = json.loads(line)
            for m, (mode, fn) in METRICS.items():
                if r["mode"] == mode and (v := fn(r)) is not None:
                    vals[m][r["instance"]].append(float(v))
    return {m: {i: np.mean(v) for i, v in d.items()} for m, d in vals.items()}


def table(run_dirs):
    """{metric: (mean, lo, hi, n instances)} in percent."""
    seeds = [per_instance(d) for d in run_dirs]
    rng = np.random.default_rng(0)
    out = {}
    for m in METRICS:
        ids = sorted(set.intersection(*(set(s[m]) for s in seeds)))
        x = np.mean([[s[m][i] for i in ids] for s in seeds], axis=0)  # seed-average per instance
        boot = x[rng.integers(len(x), size=(B, len(x)))].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[m] = (100 * x.mean(), 100 * lo, 100 * hi, len(x))
    return out


def main(run_dirs):
    for m, (mean, lo, hi, n) in table(run_dirs).items():
        print(f"{m:16s} {mean:5.1f} $\\pm$ {(hi-lo)/2:.1f}   "
              f"[{lo:.1f}, {hi:.1f}]   n={n} instances, {len(run_dirs)} seeds")


if __name__ == "__main__":
    main(sys.argv[1:])

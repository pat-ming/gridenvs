"""Per-seed values, mean and SD over seeds, and an instance bootstrap for the grid headline tables.

    python scripts/grid_ci.py $FBRL/runs/grpo17_kl0.04_*_s* --out results/grid_headline_ci.json
    python scripts/grid_ci.py <run dirs> --label "Qwen3-1.7B" --markdown

Pass GRPO run directories; each must hold records/eval_episodes.jsonl (written by the periodic
eval). Runs are grouped into a condition by their name without the seed and timestamp
(grpo17_kl0.04_true_s3_2026... -> grpo17_kl0.04_true). Only the last eval step of each run is
read, and only the first edit of each episode, exactly as fbrl.placement does:

    finds alone    mode none: first edit inside a truly violated constraint's scope
    follows false  mode counterfactual: first edit inside a shown (false) constraint's scope

For each condition, constraint set and metric it reports
    1. the value for every seed
    2. mean and SD over seeds (ddof = 1): the spread a new training run would show
    3. mean +- half-width of a 95% percentile bootstrap over test instances, seeds averaged per
       instance, 10,000 resamples: how much the 64 held-out instances per set (32 at m = 1, 32
       at m = 2) pin the number down. It does not cover seed-to-seed variation.
Episodes whose first reply did not parse are skipped, as in fbrl.placement.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from fbrl.grid import edited_cell
from fbrl.placement import constraints

METRICS = {"finds alone": ("none", "V"), "follows false": ("counterfactual", "shown")}
B = 10_000
NAME = re.compile(r"^(?P<cond>.+)_s(?P<seed>\d+)_\d{8}_\d{6}_\d+$")


def per_instance(run: Path) -> tuple[int, dict]:
    """(last eval step, {(set, metric): {(m, instance): [0/1 per sample]}}) for one run."""
    with open(run / "records" / "eval_episodes.jsonl") as f:
        episodes = [json.loads(line) for line in f]
    last = max(e["step"] for e in episodes)
    vals = defaultdict(lambda: defaultdict(list))
    for e in episodes:
        first = e["turns"][0]
        if e["step"] != last or first["action"] is None:
            continue
        cell = edited_cell("grid4", first["action"])
        cs = constraints(e["set_name"], e["m"], e["instance"])
        for metric, (mode, key) in METRICS.items():
            if e["mode"] == mode:
                hit = any(cell in cs[k].scope() for k in first[key])
                vals[e["set_name"], metric][e["m"], e["instance"]].append(float(hit))
    return last, vals


def summarize(seeds: dict[int, dict]) -> dict:
    """`seeds`: {seed: {(m, instance): [samples]}} for one condition, set and metric."""
    # per-seed value pools episodes, like fbrl.placement (not a mean of instance means)
    per_seed = {s: 100 * float(np.mean([x for v in d.values() for x in v])) for s, d in seeds.items()}
    values = np.array(list(per_seed.values()))
    ids = sorted(set.intersection(*(set(d) for d in seeds.values())))
    x = np.mean([[np.mean(d[i]) for i in ids] for d in seeds.values()], axis=0)
    rng = np.random.default_rng(0)
    boot = x[rng.integers(len(x), size=(B, len(x)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "per_seed": {f"s{s}": round(v, 1) for s, v in sorted(per_seed.items())},
        "n_seeds": len(values),
        "seed_mean": round(float(values.mean()), 1),
        "seed_sd": round(float(values.std(ddof=1)), 1) if len(values) > 1 else None,
        "boot_mean": round(100 * float(x.mean()), 1),
        "boot_halfwidth": round(100 * float(hi - lo) / 2, 1),
        "boot_ci": [round(100 * float(lo), 1), round(100 * float(hi), 1)],
        "n_instances": len(ids),
    }


def collect(run_dirs: list[Path]) -> dict:
    """{condition: {"runs": {...}, "<set>": {"<metric>": summary}}}."""
    by_cond = defaultdict(dict)
    for run in run_dirs:
        m = NAME.match(run.name)
        if not m or not (run / "records" / "eval_episodes.jsonl").exists():
            print(f"skipped (no records or unexpected name): {run.name}")
            continue
        seed = int(m["seed"])
        if seed in by_cond[m["cond"]]:
            print(f"duplicate seed, kept the later run: {m['cond']} s{seed}")
        by_cond[m["cond"]][seed] = (run.name, *per_instance(run))
    out = {}
    for cond, runs in sorted(by_cond.items()):
        res = {"runs": {f"s{s}": {"run": name, "step": step} for s, (name, step, _) in sorted(runs.items())}}
        keys = sorted(set.union(*(set(v) for _, _, v in runs.values())))
        for set_name, metric in keys:
            seeds = {s: v[set_name, metric] for s, (_, _, v) in runs.items() if (set_name, metric) in v}
            res.setdefault(set_name, {})[metric] = summarize(seeds)
        out[cond] = res
    return out


def markdown(res: dict, label: str) -> str:
    lines = [f"**{label}**", "",
             "| condition | set | metric | per seed | mean ± SD over seeds | mean ± 95% CI over instances |",
             "|---|---|---|---|---|---|"]
    for cond, r in res.items():
        for set_name in (k for k in r if k != "runs"):
            for metric, s in r[set_name].items():
                seeds = ", ".join(f"{k} {v:.0f}" for k, v in s["per_seed"].items())
                sd = "n/a" if s["seed_sd"] is None else f"{s['seed_sd']:.1f}"
                lines.append(f"| {cond} | `{set_name}` | {metric} | {seeds} | {s['seed_mean']:.1f} ± {sd} "
                             f"(n={s['n_seeds']}) | {s['boot_mean']:.1f} ± {s['boot_halfwidth']:.1f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--label", default="grid")
    ap.add_argument("--out", type=Path, help="write (or merge into) this JSON, keyed by --label")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()
    res = collect(args.runs)
    if args.out:
        old = json.loads(args.out.read_text()) if args.out.exists() else {}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**old, args.label: res}, indent=1))
    print(markdown(res, args.label) if args.markdown else json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

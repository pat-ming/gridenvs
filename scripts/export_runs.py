"""Copy each finished run's config, launch metadata and summary into experiments/, and write
experiments/runs.csv with one row per run and a link to its W&B page.

    python scripts/export_runs.py $FBRL/runs experiments

Checkpoints, rollouts and W&B caches stay on the cluster; W&B has the metrics and artifacts.
"""

import csv
import json
import shutil
import sys
from pathlib import Path

import yaml

WANDB = "https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/"


def main(src: Path, out: Path):
    rows = []
    for run in sorted(src.iterdir()):
        summary = run / "summary.json"
        if (
            not summary.exists()
            or json.loads(summary.read_text()).get("status") != "finished"
        ):
            continue
        dest = out / run.name
        dest.mkdir(parents=True, exist_ok=True)
        for f in ("config.yaml", "meta.json", "summary.json"):
            if (run / f).exists():
                shutil.copy(run / f, dest / f)
        cfg = (
            yaml.safe_load((run / "config.yaml").read_text())
            if (run / "config.yaml").exists()
            else {}
        )
        s = json.loads(summary.read_text())
        wb = sorted((run / "wandb").glob("run-*")) if (run / "wandb").exists() else []
        env = cfg.get("env", {}) or {}
        rows.append(
            {
                "run": run.name,
                "name": s.get("name", ""),
                "model": Path(str((cfg.get("model") or {}).get("name", ""))).name,
                "task": env.get("name", ""),
                "condition": env.get("mode", ""),
                "seed": (cfg.get("experiment") or {}).get("seed", ""),
                "steps": s.get("global_step", ""),
                "gpu_hours": s.get("gpu_hours", ""),
                "wandb": WANDB + wb[-1].name.rsplit("-", 1)[-1] if wb else "",
            }
        )
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "runs")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

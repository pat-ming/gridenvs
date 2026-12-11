"""Mean and 95% bootstrap CI of the faulty-line probe's balanced accuracy (report table "lean-probe").

    python scripts/probe_ci.py            # reads results/interp/probe_pred_<size>_<model>.pt

Each file (leanrepair.probe_ci) holds one model's test predictions per layer. The layer is the
best one on the test set, as in the table. The 356 test instances are resampled 10,000 times
with the same draw for every model; balanced accuracy is recomputed on each resample and
seeds are averaged within a resample. The interval covers the choice of test instances, with
the probe and its layer held fixed; it does not cover training-seed or probe-fitting variation.
"""
import json
from pathlib import Path

import numpy as np
import torch

B = 10_000
ROOT = Path(__file__).resolve().parents[1] / "results"
ARMS = {"warm start": ["theta_0"], "no hint": ["theta_A_s0", "theta_A_s1"], "Lean's error": ["theta_C_s0", "theta_C_s1"]}


def balanced(pred: np.ndarray, Y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Balanced accuracy for every resample. pred, Y (n, K) bool; idx (B, n)."""
    p, y = pred[idx], Y[idx]  # (B, n, K)
    tpr = (p & y).sum(1) / np.maximum(y.sum(1), 1)
    tnr = (~p & ~y).sum(1) / np.maximum((~y).sum(1), 1)
    return ((tpr + tnr) / 2).mean(1)


def load(size: str, name: str, key: str = ""):
    d = torch.load(ROOT / "interp" / f"probe_pred_{size}_{name}.pt", weights_only=False)
    layer = max(d["bal" + key], key=d["bal" + key].get)
    return d["pred" + key][layer].numpy(), d["Y"].numpy(), layer, d["bal" + key][layer]


def main():
    out, rows = {}, []
    for size in ("1.7b", "4b"):
        n = len(load(size, "theta_0")[1])
        idx = np.random.default_rng(0).integers(n, size=(B, n))
        boots = {}
        for arm, names in ARMS.items():
            for key, tag in (("", arm), ("_shuffled", arm + " (shuffled labels)")):
                per = [load(size, m, key) for m in names]
                boot = np.mean([balanced(p, y, idx) for p, y, _, _ in per], axis=0)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                boots[tag] = boot
                out[f"{size} {tag}"] = {
                    "per_seed": {m: round(float(b), 3) for m, (_, _, _, b) in zip(names, per)},
                    "layers": {m: int(l) for m, (_, _, l, _) in zip(names, per)},
                    "mean": round(float(np.mean([b for *_, b in per])), 3),
                    "halfwidth": round(float(hi - lo) / 2, 3), "ci": [round(float(lo), 3), round(float(hi), 3)],
                    "n_instances": n, "n_seeds": len(names)}
        for a, b in (("Lean's error", "no hint"), ("Lean's error", "warm start"), ("no hint", "warm start")):
            d = boots[a] - boots[b]
            lo, hi = np.percentile(d, [2.5, 97.5])
            out[f"{size} {a} minus {b}"] = {"mean": round(float(out[f'{size} {a}']['mean'] - out[f'{size} {b}']['mean']), 3),
                                            "ci": [round(float(lo), 3), round(float(hi), 3)]}
        f = lambda t: f"{out[f'{size} {t}']['mean']:.2f} ± {out[f'{size} {t}']['halfwidth']:.2f}"
        rows.append(f"| Qwen3-{size.upper()} | {f('warm start')} | {f('no hint')} | {f(chr(76) + chr(101) + 'an' + chr(39) + 's error')} |")
    (ROOT / "probe_ci.json").write_text(json.dumps(out, indent=1))
    print("| Model | Warm start | No hint | Lean's error |\n|---|---|---|---|\n" + "\n".join(rows))
    for k, v in out.items():
        print(f"{k:42s} {json.dumps(v)}")


if __name__ == "__main__":
    main()

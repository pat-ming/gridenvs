"""Report figures, one dot per seed. Reads run records and the decision-probe JSONs.

    python -m fbrl.figures --out results/figures

Color marks the training hint wherever it appears, in the slide deck's colors (no hint blue,
true red, noise green, flag purple); everything else is gray, with the x labels or the legend
saying what it is.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fbrl.errorbars import per_seed, seed_runs
from fbrl.placement import placement

ARM_COLOR = {
    "none": "#61AFEF",
    "true": "#E06C75",
    "noise": "#98C379",
    "flag": "#C678DD",
}
INK, INK2, GRID = "#282C34", "#8B93A1", "#E6E8EB"
DECISION = Path("results/interp/decision")

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.bbox": "tight",
    }
)


def save(fig, path: Path):
    """PDF for the report, PNG to look at."""
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def strip(ax, groups: list[list[float]], labels: list[str], rng):
    """One dot per seed in its training hint's color, a dark tick at the mean."""
    for i, (values, label) in enumerate(zip(groups, labels)):
        x = i + rng.uniform(-0.12, 0.12, len(values))
        color = ARM_COLOR.get(label, INK2)
        ax.scatter(x, values, s=16, color=color, linewidths=0, zorder=3)
        if values:
            ax.plot([i - 0.25, i + 0.25], [np.mean(values)] * 2, color=INK, lw=1.5)
    ax.set_xticks(range(len(labels)), labels, fontsize=6.5)
    ax.set_ylim(-4, 104)
    ax.set_xlim(-0.6, len(labels) - 0.4)


def behaviour(out: Path, rng):
    panels = {
        "Qwen3-1.7B, grid": (
            "distinct",
            "grpo17_kl0.04_{}",
            ["none", "noise", "flag", "true"],
        ),
        "SmolLM3-3B, grid": (
            "distinct",
            "grposm3_lr1e-05_kl0.04_{}",
            ["none", "noise", "flag", "true"],
        ),
        "Qwen3-1.7B, Sudoku": (
            "n4/m1",  # trained on one wrong cell
            "grpo17sud4m1_kl0.04_{}",
            ["none", "noise", "true"],
        ),
    }
    # SmolLM3's flag runs were launched without the lr in the name
    prefix_for = {("SmolLM3-3B, grid", "flag"): "grposm3_kl0.04_flag"}
    fig, axes = plt.subplots(
        2, 3, figsize=(6.2, 3.6), sharey=True, gridspec_kw={"wspace": 0.12}
    )
    for col, (title, (set_name, pattern, arms)) in enumerate(panels.items()):
        by_m = "/m" in set_name
        rows = {
            a: per_seed(prefix_for.get((title, a), pattern.format(a)), by_m)
            for a in arms
        }
        for row, measure in enumerate(["find_alone", "follow_false"]):
            key = f"{set_name}/{measure}"
            strip(axes[row, col], [[r[key] for r in rows[a]] for a in arms], arms, rng)
        axes[0, col].set_title(title, fontsize=8, color=INK)
    axes[0, 0].set_ylabel("finds the violation\nwith no hint (%)")
    axes[1, 0].set_ylabel("follows a false\nhint (%)")
    fig.supxlabel("hint during training", fontsize=8, color=INK)
    save(fig, out / "behaviour")


def reliability(out: Path, rng):
    levels = ["100", "95", "80", "50"]
    models = {
        "Qwen3-1.7B": (
            "o",
            ["grpo17_kl0.04_true"] + [f"grpo17rel_kl0.04_true{p}" for p in levels[1:]],
        ),
        "SmolLM3-3B": (
            "s",
            ["grposm3_lr1e-05_kl0.04_true", "grposm3rel_kl0.04_true95"]
            + [f"grposm3rel_kl0.04_true{p}+grposm3_kl0.04_true{p}" for p in levels[2:]],
        ),
    }
    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    for (name, (marker, arms)), shift, shade in zip(
        models.items(), [-0.15, 0.15], [INK, INK2]
    ):
        for i, arm in enumerate(arms):
            v = [r["distinct/follow_false"] for r in per_seed(arm)]
            x = i + shift + rng.uniform(-0.06, 0.06, len(v))
            ax.scatter(
                x,
                v,
                marker=marker,
                s=16,
                color=shade,
                linewidths=0,
                label=name if i == 0 else None,
                zorder=3,
            )
    ax.set_xticks(range(len(levels)), [f"{p}%" for p in levels])
    ax.set_xlabel("how often the training hint was right")
    ax.set_ylabel("follows a false hint (%)")
    ax.set_ylim(-4, 104)
    ax.legend(loc="lower left")
    save(fig, out / "reliability")


def curves(ax, prefix: str, key: str, color: str, label: str):
    for i, run in enumerate(seed_runs(prefix)):
        by_step = placement(run, by_m="/m" in key)
        steps = sorted(by_step)
        ax.plot(
            steps,
            [by_step[s][key] for s in steps],
            color=color,
            lw=1.2,
            alpha=0.85,
            label=label if i == 0 else None,
        )


def recovery(out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.2), sharey=True)
    panels = [
        ("grid", "distinct/find_alone", "grpo17_kl0.04_none", "grpo17_cont_none_fromC"),
        (
            "Sudoku",
            "n4/m1/find_alone",
            "grpo17sud4m1_kl0.04_none",
            "grpo17sud4_cont600_none_true",
        ),
    ]
    for ax, (title, key, scratch, cont) in zip(axes, panels):
        curves(ax, scratch, key, ARM_COLOR["none"], "from the warm start")
        curves(ax, cont, key, ARM_COLOR["true"], "after true-hint training")
        ax.set_title(f"Qwen3-1.7B, {title}", fontsize=8, color=INK)
        ax.set_xlabel("GRPO steps with no hint")
        ax.set_ylim(-4, 104)
    axes[0].set_ylabel("finds the violation\nwith no hint (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    save(fig, out / "recovery")


def probe_vs_policy(out: Path):
    """Per Sudoku model: how well a probe reads the wrong column vs how much the policy
    puts on it, at the decision position."""
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4), sharey=True)
    for ax, mode, title in zip(
        axes, ["none", "counterfactual"], ["no hint", "phantom (false) hint"]
    ):
        models = {}
        for f in sorted(DECISION.glob(f"decisionsud4*_{mode}.json")):
            models |= {
                k: v
                for k, v in json.loads(f.read_text()).items()
                if isinstance(v, dict) and "broken" in v
            }
        for name, v in models.items():
            arm = name.rsplit("_s", 1)[0]
            probe = max(v["broken"], key=lambda r: r["balanced_acc"])["exact"]
            color = ARM_COLOR.get(arm, INK2)
            ax.scatter(
                v["p_broken"],
                probe,
                s=22,
                color=color,
                linewidths=0.6,
                edgecolors="white",
                zorder=3,
            )
            if arm == "theta0":
                ax.annotate(
                    "warm start",
                    (v["p_broken"], probe),
                    xytext=(4, -9),
                    textcoords="offset points",
                    color=INK2,
                    fontsize=7,
                )
        ax.plot([0, 1], [0, 1], color=GRID, lw=0.8, zorder=1)
        ax.text(0.62, 0.55, "probe = policy", rotation=33, color=INK2, fontsize=7)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("policy's probability on the wrong column")
    axes[0].set_ylabel("probe accuracy, wrong column")
    for arm, color in ARM_COLOR.items():
        axes[1].scatter([], [], s=22, color=color, label=f"trained: {arm}")
    axes[1].legend(loc="lower right")
    save(fig, out / "probe_vs_policy")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    behaviour(args.out, rng)
    reliability(args.out, rng)
    recovery(args.out)
    probe_vs_policy(args.out)

"""Report figures in the slide deck's style, one dot or line per seed.

    python -m fbrl.figures --out results/figures [--dark]

Colors carry the same meaning as in the deck: blue is finding the problem alone, red is
following a false hint, purple is what a probe reads, orange is what the policy does, and gray
is the warm start or anything else. --dark renders on the deck's background instead of white.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from fbrl.errorbars import per_seed, seed_runs
from fbrl.placement import placement

BLUE, RED, PURPLE, ORANGE, GRAY = "#61AFEF", "#E06C75", "#C678DD", "#E5A050", "#8B93A1"
THEMES = {
    "light": {
        "bg": "white",
        "fg": "#282C34",
        "muted": "#6B7280",
        "grid": "#E6E8EB",
        "band": "#F3F4F6",
        "dot": "white",
    },
    "dark": {
        "bg": "#282C32",
        "fg": "#D7DAE0",
        "muted": "#8B93A1",
        "grid": "#3A404A",
        "band": "#30353D",
        "dot": "#1E2227",
    },
}
DECISION = Path("results/interp/decision")
FONTS = Path.home() / ".local/share/fonts/JetBrainsMono"
PCT = ([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])


def style(theme: dict):
    for f in (
        "JetBrainsMonoNerdFontMono-Regular.ttf",
        "JetBrainsMonoNerdFontMono-Bold.ttf",
    ):
        if (FONTS / f).exists():
            font_manager.fontManager.addfont(str(FONTS / f))
    plt.rcParams.update(
        {
            "font.family": ["JetBrainsMono Nerd Font Mono", "DejaVu Sans Mono"],
            "font.size": 8.5,
            "text.color": theme["fg"],
            "axes.labelcolor": theme["muted"],
            "axes.edgecolor": theme["muted"],
            "axes.facecolor": theme["bg"],
            "figure.facecolor": theme["bg"],
            "savefig.facecolor": theme["bg"],
            "xtick.color": theme["muted"],
            "ytick.color": theme["muted"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "savefig.bbox": "tight",
        }
    )


def save(fig, path: Path):
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=220)
    plt.close(fig)


def behaviour(out: Path, t: dict):
    """Grouped bars per training condition: finds alone (blue), follows false (red)."""
    panels = [
        (
            "Qwen3-1.7B · grid",
            "distinct",
            "grpo17_kl0.04_{}",
            ["none", "noise", "flag", "true"],
        ),
        (
            "SmolLM3-3B · grid",
            "distinct",
            "grposm3_lr1e-05_kl0.04_{}",
            ["none", "noise", "flag", "true"],
        ),
        (
            "Qwen3-1.7B · Sudoku",
            "n4/m1",
            "grpo17sud4m1_kl0.04_{}",
            ["none", "noise", "true"],
        ),
    ]
    # SmolLM3's flag runs were launched without the lr in the name
    prefix_for = {("SmolLM3-3B · grid", "flag"): "grposm3_kl0.04_flag"}
    label = {"none": "none", "noise": "noise", "flag": "flag", "true": "true"}
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(5.5, 2.2),
        sharey=True,
        gridspec_kw={"width_ratios": [4, 4, 3], "wspace": 0.1},
    )
    w = 0.38
    for ax, (title, key, pattern, arms) in zip(axes, panels):
        for i, arm in enumerate(arms):
            rows = per_seed(
                prefix_for.get((title, arm), pattern.format(arm)), "/m" in key
            )
            for j, (measure, color) in enumerate(
                (("find_alone", BLUE), ("follow_false", RED))
            ):
                vals = [r[f"{key}/{measure}"] for r in rows]
                x = i + (j - 0.5) * w
                ax.bar(x, np.mean(vals), w * 0.9, color=color, alpha=0.9)
                ax.scatter(
                    np.full(len(vals), x),
                    vals,
                    s=10,
                    color=t["dot"],
                    edgecolor=t["fg"],
                    lw=0.6,
                    zorder=3,
                )
        if key == "distinct":  # one broken column of four
            ax.axhline(25, color=t["muted"], lw=0.7, ls=":")
        ax.set_xticks(
            range(len(arms)), [label[a] for a in arms], color=t["fg"], fontsize=7.5
        )
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, fontsize=8, color=t["fg"], loc="left")
        ax.set_ylim(0, 105)
    axes[0].set_yticks(*PCT)
    axes[0].text(0.15, 27, "chance", color=t["muted"], fontsize=7, va="bottom")
    axes[0].bar(0, 0, color=BLUE, label="finds the problem alone")
    axes[0].bar(0, 0, color=RED, label="follows a false hint")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        ncol=2,
        bbox_to_anchor=(0.06, 1.1),
    )
    fig.supxlabel("hint during training", fontsize=8, color=t["muted"], y=-0.06)
    save(fig, out / "behaviour")


def reliability(out: Path, t: dict):
    """Follows a false hint after training with a hint right 100/95/80/50% of the time."""
    levels = ["100", "95", "80", "50"]
    models = [
        (
            "Qwen3-1.7B · grid",
            "o",
            ["grpo17_kl0.04_true"] + [f"grpo17rel_kl0.04_true{p}" for p in levels[1:]],
            None,
        ),
        (
            "SmolLM3-3B · grid",
            "s",
            ["grposm3_lr1e-05_kl0.04_true", "grposm3rel_kl0.04_true95"]
            + [f"grposm3rel_kl0.04_true{p}+grposm3_kl0.04_true{p}" for p in levels[2:]],
            None,
        ),
        (
            "Qwen3-1.7B · Sudoku",
            "D",
            [
                "grpo17sud4m1_kl0.04_true",
                None,
                "grpo17sud4m1_kl0.04_true80",
                "grpo17sud4m1_kl0.04_true50",
            ],
            "n4/m1",
        ),
    ]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(5.5, 2.0))
    for (name, marker, arms, key), shift in zip(models, [-0.2, 0, 0.2]):
        key = key or "distinct"
        for i, arm in enumerate(arms):
            if arm is None:
                continue
            v = [r[f"{key}/follow_false"] for r in per_seed(arm, "/m" in key)]
            x = i + shift + rng.uniform(-0.04, 0.04, len(v))
            ax.scatter(
                x,
                v,
                marker=marker,
                s=22,
                color=RED,
                edgecolor=t["fg"],
                lw=0.5,
                zorder=3,
                label=name if i == 0 else None,
            )
    for i in range(1, len(levels)):
        ax.axvline(i - 0.5, color=t["grid"], lw=0.6)
    ax.set_xticks(range(len(levels)), [f"{p}%" for p in levels], color=t["fg"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("how often the training hint was right")
    ax.set_yticks(*PCT)
    ax.set_ylim(-5, 108)
    ax.set_ylabel("follows a false hint")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=3,
        fontsize=7.5,
        handletextpad=0.2,
    )
    save(fig, out / "reliability")


def load(names: list[str]) -> dict:
    models = {}
    for n in names:
        f = DECISION / f"{n}.json"
        if f.exists():
            models |= {
                k: v
                for k, v in json.loads(f.read_text()).items()
                if isinstance(v, dict) and "broken" in v
            }
    return models


def probe_vs_policy(out: Path, t: dict):
    """Dumbbells under a false hint: probe accuracy (purple) against the policy's
    probability on the broken column (orange)."""
    panels = [
        (
            "grid · probe balanced accuracy",
            "balanced_acc",
            load(["decision17_cf", "decision17_s34_counterfactual"]),
            [("warm", "theta0")]
            + [(f"s{i}", f"theta_C_s{i}") for i in range(5)]
            + [("no\nhint", "theta_A_s1")],
        ),
        (
            "Sudoku · probe exact accuracy",
            "exact",
            load(
                [
                    "decisionsud4_counterfactual",
                    "decisionsud4_seeds_counterfactual",
                    "decisionsud4_true4_counterfactual",
                ]
            ),
            None,
        ),
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(5.5, 2.3), sharey=True, gridspec_kw={"wspace": 0.1}
    )
    for ax, (title, score, models, order) in zip(axes, panels):
        if order is None:  # Sudoku names: theta0, true_s0..4, none_s0..4, noise_s0..4
            order = (
                [("warm", "theta0")]
                + [
                    (f"s{i}", k)
                    for i in range(5)
                    for k in models
                    if k.startswith("true") and k.endswith(f"s{i}")
                ][:5]
                + [("no\nhint", k) for k in models if k.startswith("none")][:1]
            )
        for i, (label, k) in enumerate(order):
            v = models[k]
            p = 100 * max(v["broken"], key=lambda r: r["balanced_acc"])[score]
            e = 100 * v["p_broken"]
            ax.plot([i, i], [e, p], color=t["grid"], lw=2.2, zorder=1)
            for y, c in ((p, PURPLE), (e, ORANGE)):
                ax.scatter(i, y, s=30, color=c, edgecolor=t["fg"], lw=0.5, zorder=3)
        n_true = sum(lab.startswith("s") for lab, _ in order)
        ax.axvspan(0.5, n_true + 0.5, color=t["band"], zorder=0)
        ax.text(
            (n_true + 1) / 2,
            104,
            "trained with the true hint",
            ha="center",
            fontsize=7,
            color=t["muted"],
        )
        ax.axhline(25, color=t["muted"], lw=0.7, ls=":")
        ax.set_xticks(range(len(order)), [o[0] for o in order], color=t["fg"])
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, fontsize=8, color=t["fg"], loc="left", pad=12)
        ax.set_ylim(-5, 112)
    axes[0].set_yticks(*PCT)
    axes[0].text(
        6.45,
        27,
        "chance",
        color=t["muted"],
        fontsize=6.5,
        ha="right",
        va="bottom",
    )
    axes[0].scatter([], [], s=30, color=PURPLE, label="probe finds the broken column")
    axes[0].scatter([], [], s=30, color=ORANGE, label="model edits the broken column")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        ncol=2,
        bbox_to_anchor=(0.06, 1.14),
    )
    save(fig, out / "probe_vs_policy")


def curves(prefix: str, key: str) -> tuple[list, list]:
    """Per-seed (steps, values) for one placement measure."""
    runs = []
    for run in seed_runs(prefix):
        by_step = placement(run, by_m="/m" in key)
        steps = sorted(by_step)
        runs.append((steps, [by_step[s][key] for s in steps]))
    return runs


def mean_curve(runs: list) -> tuple[list, list]:
    n = min(len(s) for s, _ in runs)
    return runs[0][0][:n], np.mean([v[:n] for _, v in runs], axis=0)


def recovery(out: Path, t: dict):
    """Training continued without the hint. Left: finds alone, true-hint model (blue) against
    the warm start (gray). Right: the same continuations' following of a false hint (red)."""
    rows = [
        ("grid", "distinct", "grpo17_kl0.04_none", "grpo17_cont_none_fromC", 400),
        (
            "Sudoku",
            "n4/m1",
            "grpo17sud4m1_kl0.04_none",
            "grpo17sud4_cont600_none_true",
            600,
        ),
    ]
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(5.5, 3.8),
        sharey=True,
        gridspec_kw={"hspace": 0.45, "wspace": 0.12},
    )
    for (task, key, base, cont, xmax), (a1, a2) in zip(rows, axes):
        for prefix, color, ax, measure in (
            (base, GRAY, a1, "find_alone"),
            (cont, BLUE, a1, "find_alone"),
            (cont, RED, a2, "follow_false"),
        ):
            runs = curves(prefix, f"{key}/{measure}")
            for s, v in runs:
                ax.plot(s, v, color=color, lw=0.9, alpha=0.6)
            ax.plot(*mean_curve(runs), color=color, lw=2.2)
        a1.set_title(
            f"{task} · finds the problem alone", fontsize=8, color=t["fg"], loc="left"
        )
        a2.set_title(
            f"{task} · still follows a false hint",
            fontsize=8,
            color=t["fg"],
            loc="left",
        )
        for ax in (a1, a2):
            ax.axhline(80, color=t["muted"], lw=0.6, ls=":")
        a1.set_xlim(0, xmax)
        a2.set_xlim(0, max(curves(cont, f"{key}/follow_false")[0][0]))
        a1.set_yticks(*PCT)
        a1.set_ylim(0, 104)
    for ax in axes[1]:
        ax.set_xlabel("GRPO steps with no hint")
    a = axes[0, 0]
    a.text(395, 17, "after true-hint training", color=BLUE, fontsize=7, ha="right")
    a.text(395, 4, "from the warm start", color=GRAY, fontsize=7, ha="right")
    save(fig, out / "recovery")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    ap.add_argument("--dark", action="store_true", help="the deck's background")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    theme = THEMES["dark" if args.dark else "light"]
    style(theme)
    behaviour(args.out, theme)
    reliability(args.out, theme)
    probe_vs_policy(args.out, theme)
    recovery(args.out, theme)

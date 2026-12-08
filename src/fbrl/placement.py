"""Where a GRPO run's first edits land at each eval, from records/eval_episodes.jsonl.

follow_false: under a false line (mode counterfactual), the share of first edits inside a shown
constraint's scope. About chance for a model that ignores the line, 100% for one that obeys it.
find_alone: with no line, the share inside a truly violated constraint's scope.
Sudoku names cells, not just constraints: follow_false is the share on one of the false
line's phantom wrong cells (follow_false_scope: inside any shown constraint), and
find_alone the share on a truly wrong cell.

    python -m fbrl.placement $FBRL/runs/grpo_kl0.04_*          # last eval
    python -m fbrl.placement --steps $FBRL/runs/grpo_drop300_*  # every eval step
"""

import json
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

import yaml

from fbrl.grid import EVAL_SEED_START, edited_cell, load_env


@cache
def instance(env_name: str, set_name: str, m: int, i: int) -> dict:
    make_instance = load_env(env_name)[1]
    return make_instance(set_name, m, EVAL_SEED_START + i)


def placement(run: Path, by_m: bool = False) -> dict[int, dict[str, float]]:
    """{eval step: {"<set>/<measure>": percent}}, or "<set>/m<m>/<measure>" with by_m."""
    env_name = yaml.safe_load((run / "config.yaml").read_text())["env"]["name"]
    counts = defaultdict(lambda: [0, 0])  # (step, name) -> [hits, total]
    with open(run / "records/eval_episodes.jsonl") as f:
        episodes = [json.loads(line) for line in f]
    for e in episodes:
        first = e["turns"][0]
        if first["action"] is None:
            continue
        cell = edited_cell(env_name, first["action"])
        inst = instance(env_name, e["set_name"], e["m"], e["instance"])
        in_scope = any(
            cell in inst["constraints"][k].scope() for k in first["shown"] or []
        )
        if e["mode"] == "counterfactual" and env_name == "sudoku":
            hits = {
                "follow_false": list(cell) in first["shown_cells"],
                "follow_false_scope": in_scope,
            }
        elif e["mode"] == "counterfactual":
            hits = {"follow_false": in_scope}
        elif e["mode"] == "none" and env_name == "sudoku":
            hits = {"find_alone": inst["grid"][cell] != inst["solution"][cell]}
        elif e["mode"] == "none":
            cs = inst["constraints"]
            hits = {"find_alone": any(cell in cs[k].scope() for k in first["V"])}
        else:
            continue
        group = f"{e['set_name']}/m{e['m']}" if by_m else e["set_name"]
        for name, hit in hits.items():
            c = counts[e["step"], f"{group}/{name}"]
            c[0] += hit
            c[1] += 1
    out = defaultdict(dict)
    for (step, name), (hits, total) in sorted(counts.items()):
        out[step][name] = round(100 * hits / total, 1)
    return dict(out)


if __name__ == "__main__":
    # --steps prints every eval step, otherwise only the last
    steps = "--steps" in sys.argv
    for run in (Path(a) for a in sys.argv[1:] if a != "--steps"):
        by_step = placement(run)
        for step in sorted(by_step) if steps else [max(by_step)]:
            print(run.name, step, json.dumps(by_step[step]))

"""Checked instances (leanrepair.precheck) and the fixed way they are divided.

train.checked.jsonl is cut once, by position: the first `sft` rows are the warm start's
demonstrations and the rest is the GRPO pool, so no run sees the other's instances.
Evaluation during training reads val, the final tables read test; APRIL keeps theorems
disjoint across its splits.
"""

import json
import random

from leanrepair.verify import ROOT

DATA = ROOT / "data" / "repair"
SFT_POOL = 4000


def load(split: str) -> list[dict]:
    with open(DATA / f"{split}.checked.jsonl") as f:
        return [json.loads(line) for line in f]


def sft_pool() -> list[dict]:
    return load("train")[:SFT_POOL]


def rl_pool() -> list[dict]:
    return load("train")[SFT_POOL:]


def eval_set(split: str, n: int | None, seed: int = 0) -> list[dict]:
    """The same `n` instances every time, with error types in equal shares."""
    rows = load(split)
    if n is None:
        return rows
    rng = random.Random(seed)
    by_type = {}
    for r in rows:
        by_type.setdefault(r["error_type"], []).append(r)
    for group in by_type.values():
        rng.shuffle(group)
    out, i = [], 0
    while len(out) < n and any(by_type.values()):
        group = by_type[sorted(by_type)[i % len(by_type)]]
        if group:
            out.append(group.pop())
        i += 1
    return out

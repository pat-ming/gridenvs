"""The first move as three single-digit slots, so the interp tools run on any env.

grid4 replies "EDIT r c v" and sudoku "WRITE v r c". Teacher-forcing every prefix "VERB a b "
gives slot 1's distribution after "VERB ", slot 2's after "VERB a " and slot 3's after
"VERB a b ": the 5th, 3rd and last position from the end. The env is read off the set name.
"""

import importlib
from dataclasses import dataclass
from itertools import product

import torch

from fbrl.grid import ENVS, EVAL_SEED_START, load_env
from gridenvs.sudoku.instances import SETS as SUDOKU_SETS

REPLIES = {"grid4": ("EDIT", "rcv"), "sudoku": ("WRITE", "vrc")}


@dataclass
class Task:
    env: str
    set_name: str

    def __post_init__(self):
        self.env_cls, self.make_instance = load_env(self.env)
        package = ENVS[self.env][0].rsplit(".", 1)[0]
        self.violations = importlib.import_module(f"{package}.constraints").violations
        self.verb, self.order = REPLIES[self.env]
        self.side = len(self.make_instance(self.set_name, 1, EVAL_SEED_START)["grid"])

    def choices(self, slot: str) -> range:
        if slot != "v":
            return range(self.side)
        return range(10) if self.env == "grid4" else range(1, self.side + 1)

    def at(self, slot: str) -> int:
        """Position, from the end of a full "VERB a b " prefix, whose logits predict `slot`."""
        return 2 * self.order.index(slot) - 5

    def prefixes(self, tok, slots: str) -> list[list[int]]:
        """Token ids of "VERB a ..." for every choice of `slots` (a prefix of the order)."""
        out = []
        for combo in product(*(self.choices(s) for s in slots)):
            ids = tok.encode(
                " ".join([self.verb, *map(str, combo)]) + " ", add_special_tokens=False
            )
            # each digit must be its own token, with a single-space token around it
            assert [tok.decode(ids[-2 - 2 * i]) for i in range(len(combo))] == [
                str(x) for x in reversed(combo)
            ], tok.convert_ids_to_tokens(ids)
            out.append(ids)
        return out

    def tokens(self, tok, slot: str, device=None) -> torch.Tensor:
        ids = [tok.convert_tokens_to_ids(str(x)) for x in self.choices(slot)]
        return torch.tensor(ids, device=device)

    def column(self, cs: list, ks) -> int:
        """The column of the first constraint in `ks` that spans a whole column, else -1."""
        for k in ks:
            scope = cs[k].scope()
            cols = {c for _, c in scope}
            if len(cols) == 1 and len(scope) == self.side:
                return cols.pop()
        return -1


def task(set_name: str) -> Task:
    return Task("sudoku" if set_name in SUDOKU_SETS else "grid4", set_name)


def joint(logits: torch.Tensor, toks: list[torch.Tensor]) -> torch.Tensor:
    """logits (B, *choices of the prefix slots, positions, vocab), one row per teacher-forced
    prefix, with slot j read at kept position 2j -> joint over the slots (B, *choices)."""
    n_pre = logits.dim() - 3
    p = None
    for j, t in enumerate(toks):
        idx = (slice(None), *(slice(None) if i < j else 0 for i in range(n_pre)), 2 * j)
        q = logits[idx][..., t].softmax(-1)
        p = q if p is None else p[..., None] * q
    return p

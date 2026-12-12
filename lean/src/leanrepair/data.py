"""Build single-fault repair instances from APRIL (uw-math-ai/APRIL).

An instance is a Lean file whose last declaration has exactly one line replaced by a
faulty one. The lines of that declaration are numbered 0..n-1; the fault index is known
from the diff against the correct proof. Keeps declarations of MIN_LINES..MAX_LINES lines
so the line choice is one digit token.

    python -m leanrepair.data --april data/april --out data/repair
"""

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

MIN_LINES, MAX_LINES = 4, 10
MAX_CHARS = 2400  # whole file; keeps prompts under about 1k tokens
TYPES = ["tme", "lme", "thme"]  # mlme never has a single-line fault
DECL = re.compile(r"^(theorem|lemma|example)\b")
# APRIL's Lean Workbook and NuminaMath rows come without imports; they compile under the
# usual header of those datasets (checked: without it the reference proofs fail).
STANDARD_HEADER = [
    "import Mathlib",
    "import Aesop",
    "set_option maxHeartbeats 400000",
    "open BigOperators Real Nat Topology Rat",
    "",
]


def statement_end(block) -> int | None:
    """Index of the block line where the statement ends (the first one with `:=`).
    Lines after it are the proof body, the only lines an edit may touch."""
    for i, line in enumerate(block):
        if ":=" in line:
            return i
    return None


def make_instance(row):
    """Return the instance for an APRIL row, or None if it isn't a clean single-line fault."""
    good, bad = row["correct_proof"].split("\n"), row["incorrect_proof"].split("\n")
    while good and bad and not good[-1].strip() and not bad[-1].strip():
        good.pop(), bad.pop()
    if len(good) != len(bad) or len(row["incorrect_proof"]) > MAX_CHARS:
        return None
    diff = [i for i, (a, b) in enumerate(zip(good, bad)) if a != b]
    decls = [i for i, line in enumerate(bad) if DECL.match(line)]
    if len(diff) != 1 or not decls:
        return None
    start, n = decls[-1], len(bad) - decls[-1]
    fault = diff[0] - start
    end = statement_end(bad[start:])
    # At least three body lines to choose from, and the fault among them.
    if not (MIN_LINES <= n <= MAX_LINES) or end is None or fault <= end or n - 1 - end < 3:
        return None
    if not good[diff[0]].strip() or not bad[diff[0]].strip():
        return None
    msg = (row.get("error") or "").strip()
    return {
        "id": hashlib.sha1(row["incorrect_proof"].encode()).hexdigest()[:12],
        "src_hash": row["src_hash"],
        "source": row["source"],
        "error_type": row["error_type"],
        "header": bad[:start] if any(l.startswith("import ") for l in bad[:start])
        else STANDARD_HEADER + bad[:start],
        "has_imports": any(l.startswith("import ") for l in bad[:start]),
        "block": bad[start:],
        "body_start": end + 1,
        "fault": fault,
        "fixed_line": good[diff[0]],
        "error": msg,
        "april_line": row.get("line"),
    }


def build(april: Path, split: str, limit: int | None, seed: int):
    by_type = {}
    for et in TYPES:
        rows = []
        with open(april / split / f"{et}_{split}.jsonl") as f:
            for line in f:
                inst = make_instance(json.loads(line))
                if inst:
                    rows.append(inst)
        by_type[et] = rows
    rng = random.Random(seed)
    out, seen = [], set()
    # Equal share per error type as far as each type lasts, one instance per broken file.
    per = (limit // len(TYPES)) if limit else None
    for et, rows in by_type.items():
        rng.shuffle(rows)
        kept = 0
        for inst in rows:
            if inst["id"] in seen or (per is not None and kept >= per):
                continue
            seen.add(inst["id"])
            out.append(inst)
            kept += 1
    rng.shuffle(out)
    return out, {et: len(rows) for et, rows in by_type.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--april", type=Path, default=Path("data/april"))
    ap.add_argument("--out", type=Path, default=Path("data/repair"))
    ap.add_argument("--train", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split, limit in [("train", args.train), ("val", None), ("test", None)]:
        rows, avail = build(args.april, split, limit, args.seed)
        with open(args.out / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[split] = {
            "n": len(rows),
            "available_by_type": avail,
            "by_type": collections.Counter(r["error_type"] for r in rows),
            "by_source": collections.Counter(r["source"] for r in rows),
            "block_lines": collections.Counter(len(r["block"]) for r in rows),
            "fault_index": collections.Counter(r["fault"] for r in rows),
        }
        print(split, json.dumps(stats[split], sort_keys=True))
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()

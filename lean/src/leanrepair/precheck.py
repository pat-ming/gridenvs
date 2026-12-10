"""Compile every instance once, so the env starts from Lean's own verdict.

For each instance in data/repair/<split>.jsonl: the broken file must fail and the
reference fix must compile under the pinned Lean. Instances that pass both are written
with `lean` = Lean's first error on the broken file ({"line": block index, "msg"}).

    python -m leanrepair.precheck --split val --shard 0 --of 8     # one shard
    python -m leanrepair.precheck --merge                          # after all shards
"""

import argparse
import collections
import json
import time
from pathlib import Path

from leanrepair import verify
from leanrepair.env import file_text, first_error

DATA = verify.ROOT / "data" / "repair"
OUT = DATA / "checked"


def run(split: str, shard: int, of: int, limit: int | None, workers: int | None):
    rows = [json.loads(l) for l in open(DATA / f"{split}.jsonl")]
    rows = rows[:limit] if limit else rows
    rows = rows[shard::of]
    files = []
    for r in rows:
        good = list(r["block"])
        good[r["fault"]] = r["fixed_line"]
        files += [file_text(r["header"], r["block"]), file_text(r["header"], good)]
    start = time.time()
    results = verify.check_many(files, workers)
    OUT.mkdir(parents=True, exist_ok=True)
    counts = collections.Counter()
    with open(OUT / f"{split}.{shard:03d}-of-{of:03d}.jsonl", "w") as f:
        for r, bad, good in zip(rows, results[::2], results[1::2], strict=True):
            status = ("timeout" if bad.get("timeout") or good.get("timeout")
                      else "broken_compiles" if bad["ok"]
                      else "fix_fails" if not good["ok"] else "ok")
            counts[status] += 1
            r["lean"] = first_error(bad, len(r["header"]), len(r["block"]))
            r["precheck"] = {"status": status, "seconds": [bad["seconds"], good["seconds"]]}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    secs = [s for res in results for s in [res["seconds"]]]
    print(json.dumps({"split": split, "shard": shard, "n": len(rows), **counts,
                      "wall_s": round(time.time() - start),
                      "median_compile_s": sorted(secs)[len(secs) // 2] if secs else None}))


def merge():
    stats = {}
    for split in ("train", "val", "test"):
        rows = []
        for p in sorted(OUT.glob(f"{split}.*-of-*.jsonl")):
            rows += [json.loads(l) for l in open(p)]
        if not rows:
            continue
        keep = [r for r in rows if r["precheck"]["status"] == "ok"]
        with open(DATA / f"{split}.checked.jsonl", "w") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[split] = {
            "compiled": len(rows), "kept": len(keep),
            "status": collections.Counter(r["precheck"]["status"] for r in rows),
            "lean_line_is_fault": sum(r["lean"]["line"] == r["fault"] for r in keep),
            "lean_line_in_body": sum(r["lean"]["line"] is not None
                                     and r["lean"]["line"] >= r["body_start"] for r in keep),
            "by_type": collections.Counter(r["error_type"] for r in keep),
        }
        print(split, json.dumps(stats[split]))
    (DATA / "checked_stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    merge() if a.merge else run(a.split, a.shard, a.of, a.limit, a.workers)

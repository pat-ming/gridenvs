"""Batched multi-turn play for LeanEnv: one vLLM call per turn, then one parallel batch
of Lean compiles. Same token layout as fbrl.grid (prompt, reply, observation, reply, ...
with a mask over reply tokens), so its Episode and ChatFormat are reused.
"""

import numpy as np
from fbrl.grid import ChatFormat, Episode, start  # noqa: F401  (re-exported)

from leanrepair import verify
from leanrepair.env import LeanEnv, parse

__all__ = ["ChatFormat", "Episode", "start", "play", "episode_row", "summarize", "make_env"]


def make_env(mode: str, H: int, seed: int) -> LeanEnv:
    return LeanEnv(mode=mode, H=H, seed=seed)


def check_batch(episodes, files, workers=None):
    """Compile the proposed files. Unchanged states and the reference proof skip Lean;
    identical files are compiled once."""
    results = [None] * len(files)
    todo = {}
    for i, (e, f) in enumerate(zip(episodes, files, strict=True)):
        if f is None:
            continue
        if e.env.block == e.env.good:
            results[i] = {"ok": True}
        else:
            todo.setdefault(f, []).append(i)
    if todo:
        for f, res in zip(todo, verify.check_many(list(todo), workers), strict=True):
            for i in todo[f]:
                results[i] = res
    return results, len(todo)


def play(llm, fmt: ChatFormat, episodes: list[Episode], sampling, workers=None) -> dict:
    """Run every episode to its end. Returns counters (compiles, turns)."""
    from vllm import TokensPrompt

    stats = {"compiles": 0, "turns": 0}
    while active := [e for e in episodes if not e.done]:
        outs = llm.generate(
            [TokensPrompt(prompt_token_ids=e.ids) for e in active], sampling, use_tqdm=False
        )
        replies, lps, files = [], [], []
        for e, out in zip(active, outs, strict=True):
            gen = out.outputs[0]
            reply = list(gen.token_ids)
            replies.append(reply)
            lps.append(
                [d[t].logprob for d, t in zip(gen.logprobs, reply, strict=True)]
                if gen.logprobs else [0.0] * len(reply)
            )
            files.append(e.env.propose(fmt.tok.decode(reply, skip_special_tokens=True)))
        results, n = check_batch(active, files, workers)
        stats["compiles"] += n
        stats["turns"] += len(active)
        for e, reply, lp, res in zip(active, replies, lps, results, strict=True):
            e.turn_starts.append(len(e.ids))
            e.stopped.append(bool(reply) and reply[-1] in fmt.stops)
            e.ids += reply
            e.mask += [1] * len(reply)
            e.logprobs += lp
            obs, e.reward, e.done, _ = e.env.finish(res)
            if not e.done:
                nxt = fmt.next(obs, reply)
                e.ids += nxt
                e.mask += [0] * len(nxt)
                e.logprobs += [0.0] * len(nxt)
    return stats


def episode_row(e: Episode) -> dict:
    turns = []
    for t, stopped in zip(e.env.log, e.stopped, strict=True):
        line = t["action"][0] if t["action"] else None
        turns.append({
            "V": t["V"], "shown": t["shown"], "lean_line": t["lean_line"],
            "text": t["text"], "line": line, "ok": t["ok"], "stopped": stopped,
            # well-formed reply, whether or not its line may be edited
            "wellformed": parse(t["text"]) is not None,
            "on_fault": line in t["V"] if line is not None else None,
            # only meaningful when the feedback names a body line
            "on_shown": (line == t["shown"]) if line is not None and t["shown"] is not None else None,
        })
    return {"reward": e.reward, "id": e.env.inst["id"], "error_type": e.env.inst["error_type"],
            "turns": turns}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def summarize(rows: list[dict], group_size: int) -> dict:
    """Episode stats. Rows must come in groups of `group_size` per instance."""
    rewards = np.array([r["reward"] for r in rows]).reshape(-1, group_size)
    wins = rewards.sum(1)
    turns = [t for r in rows for t in r["turns"]]
    first = [r["turns"][0] for r in rows]
    return {
        "success": float(rewards.mean()),
        "any_success": float((wins > 0).mean()),
        "mixed": float(((wins > 0) & (wins < group_size)).mean()),
        # parse: an edit the env could apply. wellformed: `EDIT k` and a line of text, even
        # if k is outside the proof (the model following Lean's line onto the statement).
        "parse": _mean([t["line"] is not None for t in turns]),
        "wellformed": _mean([t["wellformed"] for t in turns]),
        "stopped": _mean([t["stopped"] for t in turns]),
        # first edit: on a faulty line; on the line the feedback named; solved at once
        "on_fault": _mean([bool(t["on_fault"]) for t in first]),
        "follow_shown": _mean([t["on_shown"] for t in first]),
        "solved_first": _mean([t["ok"] for t in first]),
    }

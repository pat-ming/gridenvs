"""Held-out evaluation of a model (hub name or checkpoint path) on Lean repair, one cell
per observation mode. GRPO runs the same `evaluate` every `eval.every` steps on its
colocated vLLM engine.

Per cell: success, any_success, mixed (share of instances whose samples disagree, where
GRPO gets a signal), parse and stop rates, and for the first edit: on_fault (it lands on
a faulty line), follow_shown (it lands on the line the feedback names; in counterfactual
mode that line is false), solved_first.

    python -m leanrepair.evaluate --config configs/eval.yaml --set model.name=<path>
"""

from harness import Run, get_config, set_seed

from leanrepair import verify
from leanrepair.instances import eval_set
from leanrepair.play import ChatFormat, episode_row, make_env, play, start, summarize


def evaluate(llm, fmt: ChatFormat, ev: dict, sampling, workers=None):
    """Returns (cells with stats, one row per episode)."""
    insts = eval_set(ev["split"], ev["n_instances"])
    k = ev["samples"]
    cells = [{"mode": m, "H": ev["H"]} for m in ev["modes"]]
    episodes = []
    for cell in cells:
        for i, inst in enumerate(insts):
            for j in range(k):
                env = make_env(cell["mode"], cell["H"], seed=i * k + j)
                episodes.append(start(env, inst, fmt))
    stats = play(llm, fmt, episodes, sampling, workers)
    per_cell, rows = len(insts) * k, []
    for c, cell in enumerate(cells):
        eps = episodes[c * per_cell : (c + 1) * per_cell]
        cell_rows = []
        for n, e in enumerate(eps):
            row = {**cell, "instance": n // k, **episode_row(e)}
            if ev.get("save_tokens"):
                row |= {"ids": e.ids, "prompt_len": e.prompt_len, "turn_starts": e.turn_starts}
            cell_rows.append(row)
        cell |= summarize(cell_rows, k)
        cell["n"] = len(insts)
        for et in sorted({r["error_type"] for r in cell_rows}):
            sub = [r for r in cell_rows if r["error_type"] == et]
            cell[f"success_{et}"] = sum(r["reward"] for r in sub) / len(sub)
        rows += cell_rows
    return cells, rows, stats


def cell_name(cell: dict) -> str:
    return f"H{cell['H']}_{cell['mode']}"


def sampling_params(ev: dict, max_reply_tokens: int, stop: int):
    from vllm import SamplingParams

    return SamplingParams(temperature=ev["temperature"], max_tokens=max_reply_tokens,
                          stop_token_ids=[stop])


def log_cells(run: Run, cells: list[dict], step: int | None) -> None:
    skip = ("mode", "H", "n")
    run.log({f"{cell_name(c)}/{s}": v for c in cells for s, v in c.items() if s not in skip},
            step=step, prefix="eval/")
    run.record("eval_cells", cells, step=step, wandb_sample=len(cells))


def main() -> None:
    from vllm import LLM

    cfg = get_config("configs/eval.yaml")
    set_seed(cfg["experiment"]["seed"], deterministic=False)
    ev = cfg["eval"]
    with Run(cfg) as run:
        run.summary["lean_selftest"] = verify.selftest()
        llm = LLM(cfg["model"]["name"], gpu_memory_utilization=0.85,
                  max_model_len=ev.get("max_model_len", 4096), seed=cfg["experiment"]["seed"])
        fmt = ChatFormat(llm.get_tokenizer(), **cfg["model"].get("chat_template_kwargs", {}))
        sampling = sampling_params(ev, cfg["env"]["max_reply_tokens"], fmt.end_of_reply)
        cells, rows, stats = evaluate(llm, fmt, ev, sampling, cfg["env"].get("workers"))
        run.record("eval_episodes", rows)
        log_cells(run, cells, step=0)
        for c in cells:
            print(c, flush=True)
        run.summary.update(cells=cells, **stats)


if __name__ == "__main__":
    main()

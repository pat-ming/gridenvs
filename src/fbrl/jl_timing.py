"""Time jlens.fitting.jacobian_for_prompt on one 128-token prompt, all source layers.

    sbatch cluster/jlens.sbatch fbrl.jl_timing --dim-batch 8 32 128
"""

import argparse
import json
import time
from pathlib import Path

import torch
from jlens.examples import load_wikitext_prompts
from jlens.fitting import jacobian_for_prompt

from fbrl.jl_common import load, wandb_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sft-qwen3-0.6b")
    ap.add_argument("--dim-batch", type=int, nargs="+", default=[8, 32, 128])
    ap.add_argument("--out", type=Path, default=Path("results/interp/jlens/timing.json"))
    args = ap.parse_args()

    assert torch.cuda.is_available(), "no CUDA"
    model, tok, _ = load(args.model)
    prompt = load_wikitext_prompts(1)[0]
    layers = list(range(model.n_layers - 1))
    run = wandb_run(
        "timing", f"jlens_timing_{args.model}",
        {"model_artifact": args.model, "source_layers": layers, "n_layers": model.n_layers,
         "d_model": model.d_model, "max_seq_len": 128, "dtype": "bfloat16",
         "dim_batch": args.dim_batch, "corpus": "Salesforce/wikitext wikitext-103-raw-v1, first record"},
        args.model,
    )
    rows = []
    for db in args.dim_batch:
        for rep in range(2):  # the first call includes CUDA warm-up
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t = time.perf_counter()
            try:
                _, seq_len, n_valid = jacobian_for_prompt(model, prompt, layers, dim_batch=db, max_seq_len=128)
            except torch.OutOfMemoryError:
                print(f"dim_batch {db}: out of memory", flush=True)
                rows.append({"dim_batch": db, "rep": rep, "oom": True})
                torch.cuda.empty_cache()
                break
            torch.cuda.synchronize()
            row = {"dim_batch": db, "rep": rep, "seconds": time.perf_counter() - t, "seq_len": seq_len,
                   "n_valid": n_valid, "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
            rows.append(row)
            print(row, flush=True)
            run.log({f"timing/{k}": v for k, v in row.items()})
    ok = [r for r in rows if "seconds" in r and r["rep"] == 1]
    best = min(ok, key=lambda r: r["seconds"])
    summary = {"best_dim_batch": best["dim_batch"], "best_seconds_per_prompt": best["seconds"],
               "est_minutes_per_100_prompt_fit": best["seconds"] * 100 / 60}
    run.summary.update(summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"config": dict(run.config), "rows": rows, **summary}, indent=1))
    print(summary)
    run.finish()


if __name__ == "__main__":
    main()

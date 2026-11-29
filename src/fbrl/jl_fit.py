"""Fit a Jacobian lens on one of our models and upload it as a W&B artifact (type `jlens`).

    sbatch cluster/jlens.sbatch fbrl.jl_fit --model sft-qwen3-0.6b --n 100

Corpus: the first n WikiText-103 (raw) train records of at least 600 characters, truncated to 128
tokens, the same loader and corpus as the released lenses (jlens.examples.load_wikitext_prompts).
Resumable: the running sum is checkpointed every prompt under $LENS/<model>/.
"""

import argparse
import json
import os
import time
from pathlib import Path

import jlens
from jlens.examples import load_wikitext_prompts

from fbrl.jl_common import ENTITY, LENS, PROJECT, load, wandb_run

CHUNK = 10  # prompts per fit() call, so progress and timing reach W&B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="W&B model artifact name, repeatable")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--dim-batch", type=int, default=32)
    args = ap.parse_args()

    import torch
    import wandb

    jlens.configure_logging()
    prompts = load_wikitext_prompts(args.n)
    for name in args.model:
        model, tok, hf = load(name)
        out = Path(LENS) / name
        out.mkdir(parents=True, exist_ok=True)
        ckpt, dest = out / f"ckpt_wikitext_n{args.n}.pt", out / f"lens_wikitext_n{args.n}.pt"
        config = {"model_artifact": name, "n_prompts": args.n, "dim_batch": args.dim_batch, "max_seq_len": 128,
                  "skip_first": 16, "source_layers": list(range(model.n_layers - 1)),
                  "target_layer": model.n_layers - 1, "dtype": "bfloat16",
                  "corpus": "Salesforce/wikitext wikitext-103-raw-v1 train, first n records >= 600 chars",
                  "seed": None}
        run = wandb_run("fit", f"jlens_fit_{name}", config, name)
        t0 = time.perf_counter()
        for end in range(CHUNK, args.n + CHUNK, CHUNK):
            t = time.perf_counter()
            lens = jlens.fit(model, prompts[:end], dim_batch=args.dim_batch, max_seq_len=128,
                             checkpoint_path=str(ckpt))
            run.log({"fit/prompts_done": lens.n_prompts, "fit/chunk_seconds": time.perf_counter() - t,
                     "fit/J_norm_first_layer": lens.jacobians[0].norm().item(),
                     "fit/J_norm_mid_layer": lens.jacobians[model.n_layers // 2].norm().item()})
        seconds = time.perf_counter() - t0
        lens.save(str(dest))
        run.summary.update({"fit_seconds": seconds, "n_prompts_fitted": lens.n_prompts,
                            "lens_mb": os.path.getsize(dest) / 1e6})
        art = wandb.Artifact(f"jlens-{name}", type="jlens", metadata=config,
                             description=f"Jacobian lens fitted on {ENTITY}/{PROJECT}/{name}:latest")
        art.add_file(str(dest))
        run.log_artifact(art)
        run.finish()
        ckpt.unlink()
        (out / "fit.json").write_text(json.dumps({**config, "fit_seconds": seconds, "n_fitted": lens.n_prompts}, indent=1))
        print(f"{name}: {lens} in {seconds:.0f}s -> {dest}", flush=True)
        del model, hf, lens
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

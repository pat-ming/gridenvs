"""Sanity check of the fitted lenses on ordinary text they were not fitted on.

    sbatch cluster/jlens.sbatch fbrl.jl_check

On held-out WikiText records (after the 100 used for fitting), at positions 16+, per layer: how often
the lens's top-1 token equals the model's own top-1 output at that position, for the J-lens and the
plain logit lens. A sound fit puts the J-lens well above the logit lens at early and middle layers.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from jlens import JacobianLens
from jlens.examples import load_wikitext_prompts

from fbrl.jl_common import LENS, MODELS, load, wandb_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-fit", type=int, default=100)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("results/interp/jlens/lens_check.json"))
    args = ap.parse_args()
    prompts = load_wikitext_prompts(args.n_fit + args.n)[args.n_fit:]
    res = {}
    for name, art in MODELS.items():
        model, tok, hf = load(art)
        lens = JacobianLens.load(os.path.join(LENS, art, f"lens_wikitext_n{args.n_fit}.pt"))
        hit = {"jlens": torch.zeros(model.n_layers - 1), "logit": torch.zeros(model.n_layers - 1)}
        total = 0
        for p in prompts:
            jl, out, _ = lens.apply(model, p, max_seq_len=128)
            ll, _, _ = lens.apply(model, p, max_seq_len=128, use_jacobian=False)
            target = out[16:].argmax(1)
            total += len(target)
            for l in lens.source_layers:
                hit["jlens"][l] += (jl[l][16:].argmax(1) == target).sum()
                hit["logit"][l] += (ll[l][16:].argmax(1) == target).sum()
        res[name] = {k: (v / total).tolist() for k, v in hit.items()} | {"positions": total}
        f = lambda xs: " ".join(f"{x:.2f}" for x in xs[::2])
        print(name, "\n  jlens", f(res[name]["jlens"]), "\n  logit", f(res[name]["logit"]), flush=True)
        run = wandb_run("readout", f"jlens_check_{name}", {"model": name, "model_artifact": art, "n_prompts": args.n,
                        "corpus": "WikiText-103 records 100.. (held out from the fit)", "metric": "top-1 agreement with model output"}, art)
        run.use_artifact(f"jlens-{art}:latest")
        for l in lens.source_layers:
            run.log({"layer": l, "check/jlens_top1_agree": res[name]["jlens"][l], "check/logit_top1_agree": res[name]["logit"][l]})
        run.finish()
        del model, hf
        torch.cuda.empty_cache()
    args.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""Is our fitting path sound? Three checks against the jacobian-lens repo's own references.

    sbatch cluster/jlens.sbatch fbrl.jl_lenseval

1. Refit on Qwen3.5-4B with the same call fbrl.jl_fit makes (bf16, WikiText, 128 tokens), on a few
   prompts, and compare each J_l with the released n = 1000 lens (cosine similarity).
2. The repo's lens-eval sets (data/evaluations): pass@k = share of expected intermediate words whose
   best lens rank over layers is <= k, for the J-lens and the plain logit lens. Run for Qwen3.5-4B
   with the released lens and with our refit, and for theta_0 and the control with our lenses.
3. Top-1 agreement with the model's own next token on held-out WikiText for Qwen3.5-4B with the
   released lens, to calibrate fbrl.jl_check.
Intermediates are scored over their single-token forms (word, " word", capitalised); the order-ops
synonym expansion is not reproduced, so that set is skipped.
"""

import argparse
import json
import os
from pathlib import Path

import torch
import transformers

import jlens
from jlens import JacobianLens
from jlens.examples import load_wikitext_prompts

from fbrl.jl_common import LENS, MODELS, load, wandb_run
from fbrl.jl_repro import LENS_FILE, LENS_REPO, LENS_REV, MODEL

SETS = ["multihop", "multilingual", "poetry", "association", "typo"]
KS = (1, 10, 100)


def forms(tok, word):
    out = set()
    for w in {word, word.lower(), word.capitalize()}:
        for s in (w, " " + w):
            ids = tok.encode(s, add_special_tokens=False)
            if len(ids) == 1:
                out.add(ids[0])
    return sorted(out)


def lens_eval(model, tok, lens, data_dir: Path) -> dict:
    res = {}
    for name in SETS:
        items = json.load(open(data_dir / f"lens-eval-{name}.json"))["items"]
        score = {kind: {k: [] for k in KS} for kind in ("jlens", "logit")}
        for it in items:
            prompt = it["prompt"].rstrip(" ") if "target" in it else it["prompt"]
            ids = model.encode(prompt)[0].tolist()
            pos = len(ids) - 1
            if name == "poetry":
                nl = [i for i, t in enumerate(ids) if "\n" in tok.decode([t])]
                pos = nl[-1]
            for kind in score:
                logits, _, _ = lens.apply(model, prompt, positions=[pos], use_jacobian=kind == "jlens")
                stack = torch.stack([logits[l][0] for l in lens.source_layers])  # [layers, vocab]
                hits = {k: [] for k in KS}
                for word in it["intermediates"]:
                    f = forms(tok, word)
                    if not f:
                        continue
                    best = min(((stack > stack[:, t: t + 1]).sum(1).min().item()) for t in f)
                    for k in KS:
                        hits[k].append(best < k)
                for k in KS:
                    if hits[k]:
                        score[kind][k].append(sum(hits[k]) / len(hits[k]))
        res[name] = {kind: {f"pass@{k}": sum(v) / len(v) for k, v in d.items()} | {"n": len(d[1])}
                     for kind, d in score.items()}
        print("   ", name, res[name], flush=True)
    return res


def top1_agree(model, lens, prompts):
    L = len(lens.source_layers)
    hit = {"jlens": torch.zeros(L), "logit": torch.zeros(L)}
    total = 0
    for p in prompts:
        jl, out, _ = lens.apply(model, p, max_seq_len=128)
        ll, _, _ = lens.apply(model, p, max_seq_len=128, use_jacobian=False)
        target = out[16:].argmax(1)
        total += len(target)
        for i, l in enumerate(lens.source_layers):
            hit["jlens"][i] += (jl[l][16:].argmax(1) == target).sum()
            hit["logit"][i] += (ll[l][16:].argmax(1) == target).sum()
    return {k: (v / total).tolist() for k, v in hit.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-refit", type=int, default=10)
    ap.add_argument("--data", type=Path, default=Path(os.environ["P"]) / "jacobian-lens/data/evaluations")
    ap.add_argument("--out", type=Path, default=Path("results/interp/jlens/lens_eval.json"))
    args = ap.parse_args()
    jlens.configure_logging()
    res = {}

    hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    model = jlens.from_hf(hf, tok)
    released = JacobianLens.from_pretrained(LENS_REPO, filename=LENS_FILE, revision=LENS_REV)
    prompts = load_wikitext_prompts(120)
    refit = jlens.fit(model, prompts[: args.n_refit], dim_batch=16, max_seq_len=128)
    cos = {l: torch.nn.functional.cosine_similarity(refit.jacobians[l].flatten(), released.jacobians[l].flatten(), dim=0).item()
           for l in released.source_layers if l in refit.jacobians}
    res["refit_vs_released_cosine"] = cos
    res["refit_layers"] = [refit.source_layers[0], refit.source_layers[-1]]
    res["released_layers"] = [released.source_layers[0], released.source_layers[-1]]
    print("cosine(refit n=%d, released n=1000) per layer:" % args.n_refit, " ".join(f"{v:.2f}" for v in cos.values()), flush=True)
    print("Qwen3.5-4B released lens"); res["qwen3.5-4b_released"] = lens_eval(model, tok, released, args.data)
    print("Qwen3.5-4B our refit"); res["qwen3.5-4b_refit"] = lens_eval(model, tok, refit, args.data)
    res["qwen3.5-4b_released_top1_agree"] = top1_agree(model, released, prompts[100:])
    f = lambda xs: " ".join(f"{x:.2f}" for x in xs[::2])
    print("Qwen3.5-4B released, next-token top-1 agreement\n  jlens", f(res["qwen3.5-4b_released_top1_agree"]["jlens"]),
          "\n  logit", f(res["qwen3.5-4b_released_top1_agree"]["logit"]), flush=True)
    del model, hf
    torch.cuda.empty_cache()

    for name in ("theta_0", "theta_D_s1_kl0.1"):
        model, tok, hf = load(MODELS[name])
        lens = JacobianLens.load(os.path.join(LENS, MODELS[name], "lens_wikitext_n100.pt"))
        print(name); res[name] = lens_eval(model, tok, lens, args.data)
        del model, hf
        torch.cuda.empty_cache()

    run = wandb_run("readout", "jlens_lens_eval", {"n_refit": args.n_refit, "sets": SETS, "ks": KS})
    run.summary.update({"refit_cosine_min": min(cos.values()), "refit_cosine_mean": sum(cos.values()) / len(cos)})
    import wandb
    t = wandb.Table(columns=["model_lens", "set", "kind", *[f"pass@{k}" for k in KS], "n"])
    for m, d in res.items():
        if isinstance(d, dict) and "multihop" in d:
            for s, kinds in d.items():
                for kind, v in kinds.items():
                    t.add_data(m, s, kind, *[v[f"pass@{k}"] for k in KS], v["n"])
    run.log({"lens_eval/pass_at_k": t})
    args.out.write_text(json.dumps(res, indent=1))
    run.finish()


if __name__ == "__main__":
    main()

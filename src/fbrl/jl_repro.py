"""Reproduce the jacobian-lens walkthrough's Qwen example (section 3) with the released lens.

    sbatch cluster/jlens.sbatch fbrl.jl_repro

Prints J-lens vs logit-lens top-5 at the "boot" token of the two-hop currency prompt. The expected
picture (walkthrough.ipynb): the J-lens shows the intermediate country at mid layers where the plain
logit lens is still noise.
"""

import json
from pathlib import Path

import torch
import transformers

import jlens
from fbrl.jl_common import wandb_run

MODEL = "Qwen/Qwen3.5-4B"
LENS_REPO, LENS_REV = "neuronpedia/jacobian-lens", "qwen-n1000"
LENS_FILE = "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens_n1000.pt"
PROMPT = "Fact: The currency used in the country shaped like a boot is"


def main():
    hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained(LENS_REPO, filename=LENS_FILE, revision=LENS_REV)
    print(model, lens, flush=True)
    run = wandb_run("repro", "jlens_repro_qwen3.5-4b",
                    {"model": MODEL, "lens": f"{LENS_REPO}@{LENS_REV}:{LENS_FILE}", "prompt": PROMPT})
    ids = model.encode(PROMPT)[0].tolist()
    pos = len(ids) - 2
    print("tokens:", [tok.decode([t]) for t in ids], "| reading position", pos, repr(tok.decode([ids[pos]])))
    layers = lens.source_layers
    jl, model_logits, _ = lens.apply(model, PROMPT, layers=layers, positions=[-2])
    ll, _, _ = lens.apply(model, PROMPT, layers=layers, positions=[-2], use_jacobian=False)
    jl_last, last_logits, _ = lens.apply(model, PROMPT, layers=layers, positions=[-1])
    top = lambda x: [tok.decode([t]) for t in x.topk(5).indices]
    rows = []
    for l in layers:
        rows.append({"layer": l, "jlens_boot": top(jl[l][0]), "logit_lens_boot": top(ll[l][0]),
                     "jlens_last": top(jl_last[l][0])})
        print(f"L{l:>2} J-lens@boot {rows[-1]['jlens_boot']}  logit-lens@boot {rows[-1]['logit_lens_boot']}"
              f"  J-lens@last {rows[-1]['jlens_last']}", flush=True)
    out = {"model": MODEL, "prompt": PROMPT, "rows": rows,
           "model_top5_at_boot": top(model_logits[0]), "model_top5_at_last": top(last_logits[0])}
    print("model output after 'boot':", out["model_top5_at_boot"], "| after 'is':", out["model_top5_at_last"])
    import wandb
    t = wandb.Table(columns=["layer", "jlens_boot", "logit_lens_boot", "jlens_last"])
    for r in rows:
        t.add_data(r["layer"], " | ".join(r["jlens_boot"]), " | ".join(r["logit_lens_boot"]), " | ".join(r["jlens_last"]))
    run.log({"repro/boot_example": t})
    p = Path("results/interp/jlens/repro_qwen3.5-4b.json")
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    run.finish()


if __name__ == "__main__":
    main()

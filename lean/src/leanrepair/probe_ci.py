"""Per-instance predictions of the faulty-line probe, for a bootstrap over test instances.

Refits the probe of Table "lean-probe" only: no hint, decision position, label = faulty line,
same code path as leanrepair.probe (fit on val, score on test, every second layer plus the last),
and saves the test predictions of every layer so balanced accuracy can be resampled.

    python -m leanrepair.probe_ci --model theta_C_s0=<path> --out results/interp/probe_pred_1.7b_theta_C_s0.pt
"""

import argparse
from pathlib import Path

import torch
from fbrl.grid import ChatFormat
from fbrl.probe import L2_GRID, fit, scores
from transformers import AutoModelForCausalLM, AutoTokenizer

from leanrepair.instances import load
from leanrepair.probe import N_LINES, collect, states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="name=path")
    ap.add_argument("--H", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--layer-step", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    name, path = args.model.split("=", 1)
    fit_insts, eval_insts = load("val"), load("test")
    n_fit = len(fit_insts)
    tok = AutoTokenizer.from_pretrained(path)
    fmt = ChatFormat(tok, enable_thinking=False)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    digits = torch.tensor([tok.convert_tokens_to_ids(str(d)) for d in range(N_LINES)], device="cuda")
    s = states(fit_insts + eval_insts, "none", fmt, args.H)
    X, _ = collect(model, s["ids"], digits, tok.pad_token_id or tok.eos_token_id, args.batch)
    X = X[:, 1]  # decision position
    label = s["broken"]
    Y = torch.nn.functional.one_hot(label, N_LINES).bool()
    classes = Y[:n_fit].any(0) & Y[n_fit:].any(0)
    Yt = Y[n_fit:][:, classes].cuda()
    layers = sorted({*range(0, X.shape[1], args.layer_step), X.shape[1] - 1})
    out = {"model": path, "name": name, "layers": layers, "Y": Yt.cpu(), "classes": classes,
           "ids": [r["id"] for r in eval_insts], "pred": {}, "pred_shuffled": {}, "bal": {}, "bal_shuffled": {}}
    for shuffle in (False, True):
        Yf = Y[:n_fit][:, classes].cuda()
        if shuffle:
            Yf = Yf[torch.randperm(len(Yf), generator=torch.Generator().manual_seed(0)).cuda()]
        a = int(0.75 * len(Yf))
        for layer in layers:
            Xf, Xt = X[:n_fit, layer].float().cuda(), X[n_fit:, layer].float().cuda()
            l2 = max(L2_GRID, key=lambda l2: scores(fit(Xf[:a], Yf[:a], l2)(Xf[a:]), Yf[a:])["balanced_acc"])
            pred = fit(Xf, Yf, l2)(Xt)
            key = "_shuffled" if shuffle else ""
            out["pred" + key][layer] = pred.cpu()
            out["bal" + key][layer] = scores(pred, Yt)["balanced_acc"]
    best = max(out["bal"], key=out["bal"].get)
    print(name, f"best layer {best} bal {out['bal'][best]:.3f} | shuffled best {max(out['bal_shuffled'].values()):.3f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)


if __name__ == "__main__":
    main()

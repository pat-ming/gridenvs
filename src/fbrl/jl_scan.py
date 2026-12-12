"""Where along the sequence does the broken column become decodable, and where does the lens say it?

    sbatch cluster/jlens.sbatch fbrl.jl_scan --model theta_D_s1_kl0.1 --mode none

The same m = 1 `distinct` states as fbrl.jl_readout, teacher-forced through "EDIT r " with the
model's own top row. At every position from the first grid token to the column decision, and every
layer (output of block l), on held-out states:
    probe_col / probe_dup   linear probe (ridge on one-hot labels, fit on separate states): the known answer
    lens_col / lens_dup     argmax of the J-lens (own lens) over the digit tokens, raw and centred
    logit_col               the same with the plain logit lens
    tok_col                 predict the column from the identity of the lens's top-1 token (majority
                            map learned on the fit states), so a non-digit word naming it would count
A cell where the probe is high and the lens is at chance holds the column in a form the lens does
not turn into a token.
"""

import argparse
import json
import os
from pathlib import Path

import torch

from jlens import JacobianLens
from jlens.hooks import ActivationRecorder

from fbrl.grid import ChatFormat
from fbrl.jl_common import LENS, MODELS, load, wandb_run
from fbrl.jl_readout import build_states

L2 = (1e-3, 1e-1, 1e1)


def ridge_acc(X, y, n_cls, n_fit):
    """Test accuracy of a ridge one-hot probe; L2 picked on the last quarter of the fit states."""
    mu, sd = X[:n_fit].mean(0), X[:n_fit].std(0) + 1e-6
    X = (X - mu) / sd
    Y = torch.nn.functional.one_hot(y, n_cls).float()
    Y = Y - Y[:n_fit].mean(0)
    a = int(0.75 * n_fit)

    def fit(lo, hi, l2):
        A = X[lo:hi].T @ X[lo:hi] + l2 * (hi - lo) * torch.eye(X.shape[1], device=X.device)
        return torch.linalg.solve(A, X[lo:hi].T @ Y[lo:hi])

    acc = lambda W, lo, hi: ((X[lo:hi] @ W).argmax(1) == y[lo:hi]).float().mean().item()
    best = max(L2, key=lambda l2: acc(fit(0, a, l2), a, n_fit))
    return acc(fit(0, n_fit, best), n_fit, len(X))


def token_map_acc(top1, y, n_fit):
    """Predict y from the top-1 token id by majority vote learned on the fit states."""
    table = {}
    for t, c in zip(top1[:n_fit].tolist(), y[:n_fit].tolist()):
        table.setdefault(t, [0] * 10)[c] += 1
    default = torch.bincount(y[:n_fit]).argmax().item()
    pred = torch.tensor([max(range(10), key=table[t].__getitem__) if t in table else default
                         for t in top1[n_fit:].tolist()])
    return (pred == y[n_fit:].cpu()).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, choices=list(MODELS))
    ap.add_argument("--mode", default="none")
    ap.add_argument("--n-fit", type=int, default=768)
    ap.add_argument("--n-eval", type=int, default=256)
    ap.add_argument("--lens-file", default="lens_wikitext_n100.pt")
    ap.add_argument("--out", type=Path, default=Path("results/interp/jlens"))
    args = ap.parse_args()
    n = args.n_fit + args.n_eval

    for name in args.model:
        art = MODELS[name]
        model, tok, hf = load(art)
        fmt = ChatFormat(tok, enable_thinking=False)
        lens = JacobianLens.load(os.path.join(LENS, art, args.lens_file))
        digits = torch.tensor([tok.convert_tokens_to_ids(str(d)) for d in range(10)], device="cuda")
        s = build_states(n, args.mode, fmt)
        # eval states first in build order (instances 0..n_eval-1, as in jl_readout); move them last
        order = torch.cat([torch.arange(args.n_eval, n), torch.arange(args.n_eval)])
        ids, col, dup = s["ids"][order], s["col"][order].cuda(), s["dup"][order].cuda()
        edit = torch.tensor(tok.encode("EDIT ", add_special_tokens=False)).expand(n, -1)
        ids_r = torch.cat([ids, edit], 1)
        with torch.no_grad():
            r_star = torch.cat([hf(input_ids=ids_r[b: b + 64].cuda()).logits[:, -1, digits[:4]].argmax(1).cpu()
                                for b in range(0, n, 64)])
        ids_c = torch.cat([ids_r, digits[r_star].cpu()[:, None],
                           torch.tensor(tok.encode(" ", add_special_tokens=False)).expand(n, -1)], 1)
        n_pos = 31 + 9 + 4 + (7 if args.mode != "none" else 0)  # grid, [line], template tail, "EDIT r "
        first = ids_c.shape[1] - n_pos
        labels = [tok.decode([t]) for t in ids_c[0, first:].tolist()]
        assert labels[-4] == "EDIT" and labels[31 if args.mode == "none" else 38] == "<|im_end|>", labels
        acts = []
        with torch.no_grad():
            for b in range(0, n, 32):
                with ActivationRecorder(model.layers, at=range(model.n_layers)) as rec:
                    model.forward(ids_c[b: b + 32].cuda())
                    acts.append(torch.stack([rec.activations[l][:, first:] for l in range(model.n_layers)], 2).half())
        acts = torch.cat(acts)  # [n, pos, layer, d]
        L = model.n_layers
        keys = ["probe_col", "probe_dup", "lens_col", "lens_col_c", "lens_dup", "lens_dup_c", "logit_col",
                "logit_col_c", "tok_col", "tok_dup"]
        res = {k: [[0.0] * L for _ in range(n_pos)] for k in keys}
        top_tokens = [[None] * L for _ in range(n_pos)]
        ev = slice(args.n_fit, None)
        with torch.no_grad():
            for p in range(n_pos):
                for l in range(L):
                    h = acts[:, p, l].float()
                    res["probe_col"][p][l] = ridge_acc(h, col, 4, args.n_fit)
                    res["probe_dup"][p][l] = ridge_acc(h, dup, 10, args.n_fit)
                    for kind in ("lens", "logit"):
                        hh = lens.transport(h, l) if (kind == "lens" and l < L - 1) else h
                        logits = model.unembed(hh).float()
                        d = logits[:, digits]
                        dc = d - d[: args.n_fit].mean(0, keepdim=True)
                        res[f"{kind}_col"][p][l] = (d[ev, :4].argmax(1) == col[ev]).float().mean().item()
                        res[f"{kind}_col_c"][p][l] = (dc[ev, :4].argmax(1) == col[ev]).float().mean().item()
                        if kind == "lens":
                            res["lens_dup"][p][l] = (d[ev].argmax(1) == dup[ev]).float().mean().item()
                            res["lens_dup_c"][p][l] = (dc[ev].argmax(1) == dup[ev]).float().mean().item()
                            top1 = logits.argmax(1).cpu()
                            res["tok_col"][p][l] = token_map_acc(top1, col.cpu(), args.n_fit)
                            res["tok_dup"][p][l] = token_map_acc(top1, dup.cpu(), args.n_fit)
                            c = torch.bincount(top1[ev]).topk(min(3, len(top1[ev].unique())))
                            top_tokens[p][l] = [[tok.decode([t]), int(k)] for k, t in zip(c.values.tolist(), c.indices.tolist())]
                print(name, p, repr(labels[p]), "probe_col max", f"{max(res['probe_col'][p]):.2f}",
                      "lens_col_c max", f"{max(res['lens_col_c'][p]):.2f}", "tok_col max", f"{max(res['tok_col'][p]):.2f}",
                      flush=True)
        out = {"model": name, "artifact": art, "mode": args.mode, "n_fit": args.n_fit, "n_eval": args.n_eval,
               "positions": labels, "top1_tokens": top_tokens, **res}
        run = wandb_run("readout", f"jlens_scan_{name}_{args.mode}", {
            "model": name, "model_artifact": art, "set": "distinct", "m": 1, "mode": args.mode, "n_fit": args.n_fit,
            "n_eval": args.n_eval, "lens": "own", "lens_file": args.lens_file, "positions": labels,
            "layers": list(range(L)), "probe": "ridge one-hot, L2 by validation"}, art)
        run.use_artifact(f"jlens-{art}:latest")
        import wandb
        t = wandb.Table(columns=["position", "token", "layer", *keys, "top1_tokens"])
        for p in range(n_pos):
            for l in range(L):
                t.add_data(p - n_pos, labels[p], l, *(res[k][p][l] for k in keys), json.dumps(top_tokens[p][l], ensure_ascii=False))
        run.log({"scan/position_by_layer": t})
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"scan_{name}_{args.mode}.json").write_text(json.dumps(out, ensure_ascii=False))
        run.finish()
        del model, hf, acts
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

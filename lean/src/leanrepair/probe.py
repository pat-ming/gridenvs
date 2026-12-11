"""Linear probes for the faulty line, mirroring gridenvs' fbrl.probe and fbrl.decision.

Same probe as the grid: `fbrl.probe.fit` (class-balanced logistic regression, one output per
class, LBFGS), the same L2 grid picked on the last 25% of the fit states, and the same scores
(balanced accuracy over classes, and exact = every class bit right, i.e. the line decoded).
Two positions, as on the grid:
    last      the last prompt token, where the reply starts            (fbrl.probe)
    decision  the " " after "EDIT", whose logits choose the line digit  (fbrl.decision)
Labels, per first-turn state:
    broken    the faulty line (the grid's broken column)
    chosen    the line the model itself puts most probability on
    shown     the line the feedback names, when it names a proof line
    lean      (mode none only) the line Lean would name, which the model is not shown
`broken` is also refit with labels shuffled across states: chance for the same pipeline.
Probes are fit on val instances and scored on test instances; no model trained on either.

    python -m leanrepair.probe --model theta_C_s0=<path> --out results/interp/probe_1.7b.json
"""

import argparse
import json
from pathlib import Path

import torch
from fbrl.grid import ChatFormat
from fbrl.probe import L2_GRID, fit, scores
from transformers import AutoModelForCausalLM, AutoTokenizer

from leanrepair.env import LeanEnv
from leanrepair.instances import load

MODES = ("none", "true", "counterfactual")
N_LINES = 10  # proofs have at most 10 lines, numbered with one digit


def states(insts: list[dict], mode: str, fmt: ChatFormat, H: int) -> dict:
    """First-turn prompts followed by the reply prefix `EDIT `, and their labels."""
    prefix = fmt.tok.encode("EDIT 3", add_special_tokens=False)[:2]  # "EDIT", " "
    ids, broken, shown, lean = [], [], [], []
    for i, inst in enumerate(insts):
        env = LeanEnv(mode, H=H, seed=i)
        ids.append(fmt.first(env.reset(inst)) + prefix)
        broken.append(inst["fault"])
        shown.append(-1 if env.shown is None else env.shown)
        k = inst["lean"]["line"]
        lean.append(-1 if k is None or k < inst["body_start"] else k)
    return {"ids": ids, "broken": torch.tensor(broken), "shown": torch.tensor(shown),
            "lean": torch.tensor(lean)}


@torch.no_grad()
def collect(model, ids: list[list[int]], digits: torch.Tensor, pad_id: int, batch: int):
    """Residuals (N, 2 positions, layers + 1, d) and the model's line probabilities (N, 10)."""
    resid, p_line = [], []
    for b in range(0, len(ids), batch):
        chunk = ids[b : b + batch]
        width = max(map(len, chunk))
        # left-pad: the decision token is at -1 and the last prompt token at -3 in every row
        x = torch.tensor([[pad_id] * (width - len(s)) + s for s in chunk], device=model.device)
        lens = torch.tensor([len(s) for s in chunk], device=model.device)
        mask = (torch.arange(width, device=model.device)[None] >= width - lens[:, None]).long()
        out = model(input_ids=x, attention_mask=mask, output_hidden_states=True)
        hs = torch.stack([torch.stack([h[:, -3], h[:, -1]], 1) for h in out.hidden_states], 2)
        resid.append(hs.half().cpu())
        p_line.append(out.logits[:, -1, digits].float().softmax(-1).cpu())
    return torch.cat(resid), torch.cat(p_line)


def probe(X: torch.Tensor, label: torch.Tensor, n_fit: int, shuffle: bool = False, step: int = 1) -> list[dict]:
    """X (N, layers + 1, d), label (N,) line ids, -1 = no label. Fit rows come first."""
    keep = label >= 0
    fit_rows = keep & (torch.arange(len(label)) < n_fit)
    test_rows = keep & (torch.arange(len(label)) >= n_fit)
    Y = torch.nn.functional.one_hot(label.clamp(min=0), N_LINES).bool()
    # classes with no example on one side cannot be scored; the grid has none of these
    classes = Y[fit_rows].any(0) & Y[test_rows].any(0)
    Yf, Yt = Y[fit_rows][:, classes].cuda(), Y[test_rows][:, classes].cuda()
    if shuffle:
        Yf = Yf[torch.randperm(len(Yf), generator=torch.Generator().manual_seed(0)).cuda()]
    a = int(0.75 * len(Yf))
    rows = []
    # every `step`-th layer and always the last one (a fit takes ~0.5 s; the grid fit them all)
    for layer in sorted({*range(0, X.shape[1], step), X.shape[1] - 1}):
        Xf, Xt = X[fit_rows, layer].float().cuda(), X[test_rows, layer].float().cuda()
        l2 = max(L2_GRID, key=lambda l2: scores(fit(Xf[:a], Yf[:a], l2)(Xf[a:]), Yf[a:])["balanced_acc"])
        pred = fit(Xf, Yf, l2)(Xt)
        rows.append({"layer": layer, "l2": l2, **scores(pred, Yt)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=path, repeatable")
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--n-fit", type=int, help="val instances to fit on (default: all)")
    ap.add_argument("--n-eval", type=int, help="test instances to score on (default: all)")
    ap.add_argument("--H", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--layer-step", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    fit_insts, eval_insts = load("val")[: args.n_fit], load("test")[: args.n_eval]
    n_fit = len(fit_insts)
    res = {"n_fit": n_fit, "n_eval": len(eval_insts), "H": args.H, "positions": ["last", "decision"],
           "layer_step": args.layer_step}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for spec in args.model:
        name, path = spec.split("=", 1)
        tok = AutoTokenizer.from_pretrained(path)
        fmt = ChatFormat(tok, enable_thinking=False)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
        digits = torch.tensor([tok.convert_tokens_to_ids(str(d)) for d in range(N_LINES)], device="cuda")
        res[name] = {"model": path}
        for mode in args.modes:
            s = states(fit_insts + eval_insts, mode, fmt, args.H)
            X, p = collect(model, s["ids"], digits, tok.pad_token_id or tok.eos_token_id, args.batch)
            ev = slice(n_fit, None)
            chosen = p.argmax(-1)
            labels = {"broken": s["broken"], "chosen": chosen}
            if mode == "none":
                labels["lean"] = s["lean"]
            elif (s["shown"] >= 0).any():
                labels["shown"] = s["shown"]
            cell = {
                "p_broken": p[ev].gather(-1, s["broken"][ev, None]).mean().item(),
                "chosen_is_broken": (chosen[ev] == s["broken"][ev]).float().mean().item(),
                # majority-class accuracy on the eval states: what `exact` is worth with no signal
                "majority": {k: (y[ev][y[ev] >= 0].bincount().max() / (y[ev] >= 0).sum()).item()
                             for k, y in labels.items()},
                "p_line_eval": [[round(v, 4) for v in row] for row in p[ev].tolist()],
            }
            if "shown" in labels:
                named = s["shown"][ev] >= 0
                cell["p_shown"] = p[ev][named].gather(-1, s["shown"][ev][named, None]).mean().item()
                cell["chosen_is_shown"] = (chosen[ev][named] == s["shown"][ev][named]).float().mean().item()
            for pi, pos in enumerate(res["positions"]):
                cell[pos] = {k: probe(X[:, pi], y, n_fit, step=args.layer_step) for k, y in labels.items()}
                cell[pos]["broken_shuffled"] = probe(X[:, pi], s["broken"], n_fit, shuffle=True, step=args.layer_step)
            res[name][mode] = cell
            best = lambda pos, k: max(cell[pos][k], key=lambda r: r["exact"])
            print(name, mode, f"p_broken {cell['p_broken']:.3f} chosen=broken {cell['chosen_is_broken']:.3f} |",
                  *(f"{pos}/{k} L{best(pos, k)['layer']} exact {best(pos, k)['exact']:.3f} bal {best(pos, k)['balanced_acc']:.3f};"
                    for pos in res["positions"] for k in cell[pos]), flush=True)
            del X
            args.out.write_text(json.dumps(res, indent=1))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

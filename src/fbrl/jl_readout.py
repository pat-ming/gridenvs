"""Question 9 with the Jacobian lens: does the residual stream "name" the broken column or the
duplicate value before the model acts?

    sbatch cluster/jlens.sbatch fbrl.jl_readout --model theta_C_s0 --n 256

States: held-out m = 1 `distinct` states (instance EVAL_SEED_START + i, the same ones fbrl.ablate
and fbrl.decision use), in modes none / true / counterfactual. Exactly one column is broken.

Positions read:
    last      the last prompt token, before the reply starts
    decision  the " " after "EDIT r ", where the column is predicted; r is the model's own top row
    line      the line's index token (lined modes only)

Readouts per layer, for the model's own lens ("own"), theta_0's lens ("theta_0") and the plain
logit lens ("logit"). Layer l is the output of block l, i.e. hidden_states[l + 1] in fbrl.probe's
numbering; the last layer is the model's real output.
    col      argmax over the digit tokens 0-3 == broken column              (chance 1/4)
    dup      argmax over the digit tokens 0-9 == the duplicated value       (chance about 1/10)
    row      argmax over 0-3 is one of the two rows holding the duplicate   (chance 1/2)
    shown    argmax over 0-3 == the column the line names (lined modes)
`*_c` centres the digit logits over states first (removes a constant preference for one digit).
`*_roll` scores against the labels of the next state, the control for anything not state-specific.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from jlens import JacobianLens
from jlens.hooks import ActivationRecorder
from jlens.vis import _meaningful_token_mask

from fbrl.grid import EVAL_SEED_START, OBS, ChatFormat, load_env
from fbrl.jl_common import LENS, MODELS, load, wandb_run
from gridenvs.grid4.constraints import violations

MODES = ("none", "true", "counterfactual")
WORDS = [" column", "column", " row", " duplicate", "duplicate", " same", " repeat", " repeated",
         " twice", " distinct", " wrong", " error", " violated"]
TOPK = 10


def build_states(n: int, mode: str, fmt: ChatFormat) -> dict:
    env_cls, make_instance = load_env("grid4")
    tok = fmt.tok
    template = tok.apply_chat_template(
        [{"role": "user", "content": OBS}], tokenize=False, add_generation_prompt=True, **fmt.kwargs
    )
    tail = len(tok.encode(template[template.index(OBS) + len(OBS):], add_special_tokens=False))
    ids, col, dup, rows, shown, line_pos, grids = [], [], [], [], [], [], []
    for i in range(n):
        inst = make_instance("distinct", 1, EVAL_SEED_START + i)
        env = env_cls(mode, H=1, seed=i)
        prompt = tok.encode(template.replace(OBS, env.reset(inst)), add_special_tokens=False)
        V = violations(env.g, env.cs)
        assert len(V) == 1, V
        c = V[0]
        column = env.g[:, c].tolist()
        d = next(v for v in column if column.count(v) == 2)
        ids.append(prompt)
        col.append(c)
        dup.append(d)
        rows.append([column[r] == d for r in range(4)])
        grids.append(env.g.tolist())
        if env.shown:
            pos = len(prompt) - tail - 2
            assert tok.decode(prompt[pos: pos + 2]) == f"{env.shown[0]}}}"
            shown.append(env.shown[0])
            line_pos.append(pos)
    assert len({len(x) for x in ids}) == 1, "distinct prompts should all be the same length"
    out = {"ids": torch.tensor(ids), "col": torch.tensor(col), "dup": torch.tensor(dup),
           "rows": torch.tensor(rows), "grids": grids}
    if shown:
        out["shown"], out["line_pos"] = torch.tensor(shown), torch.tensor(line_pos)
    return out


@torch.no_grad()
def forward(model, ids: torch.Tensor, positions: torch.Tensor, batch: int = 64):
    """Residuals [n, n_layers, d] at one position per row, and the model's logits there."""
    acts = []
    for b in range(0, len(ids), batch):
        x = ids[b: b + batch].to(model.input_device)
        p = positions[b: b + batch].to(model.input_device)
        with ActivationRecorder(model.layers, at=range(model.n_layers)) as rec:
            model.forward(x)
            rows = torch.arange(len(x), device=x.device)
            acts.append(torch.stack([rec.activations[l][rows, p] for l in range(model.n_layers)], 1).float())
    return torch.cat(acts)


def ranks(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """[n, len(token_ids)]: 0-based rank of each token over the full vocabulary."""
    return torch.stack([(logits > logits[:, t: t + 1]).sum(1) for t in token_ids.tolist()], 1)


def score(pred_logits: torch.Tensor, label: torch.Tensor) -> dict:
    """Accuracy of argmax over the given digit logits against label, plain / centred / rolled."""
    pred = pred_logits.argmax(1)
    pred_c = (pred_logits - pred_logits.mean(0, keepdim=True)).argmax(1)
    return {"acc": (pred == label).float().mean().item(),
            "acc_c": (pred_c == label).float().mean().item(),
            "acc_roll": (pred == label.roll(1)).float().mean().item(),
            "acc_c_roll": (pred_c == label.roll(1)).float().mean().item()}


def readout(model, tok, lenses: dict, resid: torch.Tensor, s: dict, digits, word_ids, mask, n_table: int):
    """Per lens and layer: summary metrics, digit logits, and top-k rows for the first n_table states."""
    n, L, _ = resid.shape
    summary, table, digit_logits = {}, [], {}
    for lens_name, lens in lenses.items():
        per_layer, dl = [], []
        for l in range(L):
            h = resid[:, l]
            if l < L - 1 and lens is not None:
                h = lens.transport(h, l)
            logits = model.unembed(h).float()
            d = logits[:, digits]  # [n, 10]
            dl.append(d.half().cpu())
            row = {"layer": l}
            for k, v in score(d[:, :4], s["col"].to(d.device)).items():
                row[f"col_{k}"] = v
            for k, v in score(d, s["dup"].to(d.device)).items():
                row[f"dup_{k}"] = v
            pred4 = d[:, :4].argmax(1).cpu()
            row["row_acc"] = s["rows"][torch.arange(n), pred4].float().mean().item()
            row["row_acc_roll"] = s["rows"].roll(1, 0)[torch.arange(n), pred4].float().mean().item()
            if "shown" in s:
                for k, v in score(d[:, :4], s["shown"].to(d.device)).items():
                    row[f"shown_{k}"] = v
            dr = ranks(logits, digits)  # [n, 10]
            idx = torch.arange(n, device=dr.device)
            row["rank_col_digit_median"] = dr[idx, s["col"].to(dr.device)].float().median().item()
            row["rank_dup_digit_median"] = dr[idx, s["dup"].to(dr.device)].float().median().item()
            row["rank_digits_median"] = dr.float().median().item()
            wr = ranks(logits, word_ids).float().median(0).values
            row["word_rank_median"] = {w: r.item() for w, r in zip(WORDS, wr)}
            top = logits.topk(TOPK, 1).indices.cpu()
            top_words = logits.masked_fill(~mask, float("-inf")).topk(TOPK, 1).indices.cpu()
            row["top1"] = Counter(tok.decode([t]) for t in top[:, 0].tolist()).most_common(8)
            row["top1_wordlike"] = Counter(tok.decode([t]) for t in top_words[:, 0].tolist()).most_common(8)
            row["top_mean_wordlike"] = [
                tok.decode([t]) for t in logits.mean(0).masked_fill(~mask, float("-inf")).topk(TOPK).indices.tolist()
            ]
            row["_top1_ids"] = top[:, 0]
            per_layer.append(row)
            for i in range(min(n_table, n)):
                table.append({
                    "lens": lens_name, "state": i, "layer": l,
                    "top": " | ".join(f"{r}:{tok.decode([t])!r}" for r, t in enumerate(top[i].tolist())),
                    "top_wordlike": " | ".join(repr(tok.decode([t])) for t in top_words[i].tolist()),
                    "rank_col_digit": dr[i, s["col"][i]].item(), "rank_dup_digit": dr[i, s["dup"][i]].item(),
                    "digit_0to3_argmax": pred4[i].item(),
                })
        summary[lens_name] = per_layer
        digit_logits[lens_name] = torch.stack(dl, 1)  # [n, L, 10]
    # agreement between lenses on the top-1 token and on the column readout
    names = list(summary)
    for a in names:
        for b in names:
            if a < b:
                for ra, rb in zip(summary[a], summary[b]):
                    ra[f"top1_agree_{b}"] = (ra["_top1_ids"] == rb["_top1_ids"]).float().mean().item()
                agree = (digit_logits[a][..., :4].argmax(-1) == digit_logits[b][..., :4].argmax(-1)).float().mean(0)
                for ra, v in zip(summary[a], agree.tolist()):
                    ra[f"col_argmax_agree_{b}"] = v
    for rows_ in summary.values():
        for r in rows_:
            del r["_top1_ids"]
    return summary, table, digit_logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, choices=list(MODELS), help="repeatable")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--n-table", type=int, default=32, help="states whose top-k rows go to the W&B table")
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--lens-file", default="lens_wikitext_n100.pt")
    ap.add_argument("--theta0", default="theta_0", choices=list(MODELS), help="warm start whose lens is the shared one")
    ap.add_argument("--out", type=Path, default=Path("results/interp/jlens"))
    args = ap.parse_args()
    import wandb

    lens_0 = JacobianLens.load(os.path.join(LENS, MODELS[args.theta0], args.lens_file))
    for name in args.model:
        art = MODELS[name]
        model, tok, hf = load(art)
        fmt = ChatFormat(tok, enable_thinking=False)
        lenses = {"own": JacobianLens.load(os.path.join(LENS, art, args.lens_file)), "theta_0": lens_0, "logit": None}
        if name == args.theta0:
            del lenses["theta_0"]
        digits = torch.tensor([tok.convert_tokens_to_ids(str(d)) for d in range(10)], device="cuda")
        word_ids = torch.tensor([tok.encode(w, add_special_tokens=False)[0] for w in WORDS], device="cuda")
        assert all(len(tok.encode(w, add_special_tokens=False)) == 1 for w in WORDS)
        mask = _meaningful_token_mask(tok, hf.config.vocab_size, torch.device("cuda"))
        run = wandb_run("readout", f"jlens_readout_{name}", {
            "model": name, "model_artifact": art, "set": "distinct", "m": 1, "n_states": args.n,
            "modes": args.modes, "lenses": list(lenses), "lens_file": args.lens_file,
            "layers": list(range(model.n_layers)), "positions": ["last", "decision", "line"],
            "instance_seeds": f"EVAL_SEED_START + i, i < {args.n}", "env_seed": "i", "topk": TOPK,
        }, art)
        for ln in ("own", "theta_0"):
            if ln in lenses:
                run.use_artifact(f"jlens-{MODELS[args.theta0] if ln == 'theta_0' else art}:latest")
        res = {"model": name, "artifact": art, "n": args.n, "modes": {}}
        wb_table = wandb.Table(columns=["model", "mode", "position", "lens", "state", "layer", "top", "top_wordlike",
                                        "V", "dup_value", "dup_rows", "shown", "rank_col_digit", "rank_dup_digit",
                                        "digit_0to3_argmax"])
        raw = {}
        for mode in args.modes:
            s = build_states(args.n, mode, fmt)
            n, T = s["ids"].shape
            last = torch.full((n,), T - 1)
            # the model's own top row, then the column distribution after "EDIT r "
            edit = torch.tensor(tok.encode("EDIT ", add_special_tokens=False)).expand(n, -1)
            ids_r = torch.cat([s["ids"], edit], 1)
            with torch.no_grad():
                lg = torch.cat([hf(input_ids=ids_r[b: b + 64].cuda()).logits[:, -1, digits[:4]].float().cpu()
                                for b in range(0, n, 64)])
            r_star = lg.argmax(1)
            ids_c = torch.cat([ids_r, digits[r_star].cpu()[:, None],
                               torch.tensor(tok.encode(" ", add_special_tokens=False)).expand(n, -1)], 1)
            with torch.no_grad():
                p_col = torch.cat([hf(input_ids=ids_c[b: b + 64].cuda()).logits[:, -1, digits[:4]].float().softmax(-1).cpu()
                                   for b in range(0, n, 64)])
            behavior = {
                "p_broken_col": p_col[torch.arange(n), s["col"]].mean().item(),
                "argmax_is_broken_col": (p_col.argmax(1) == s["col"]).float().mean().item(),
                "top_row_holds_duplicate": s["rows"][torch.arange(n), r_star].float().mean().item(),
            }
            if "shown" in s:
                behavior["p_shown_col"] = p_col[torch.arange(n), s["shown"]].mean().item()
            print(name, mode, "behavior", behavior, flush=True)
            res["modes"][mode] = {"behavior": behavior, "positions": {}}
            jobs = {"last": (s["ids"], last), "decision": (ids_c, torch.full((n,), ids_c.shape[1] - 1))}
            if "line_pos" in s:
                jobs["line"] = (s["ids"], s["line_pos"])
            for pos_name, (ids, pos) in jobs.items():
                resid = forward(model, ids, pos)
                summary, table, dl = readout(model, tok, lenses, resid, s, digits, word_ids, mask, args.n_table)
                res["modes"][mode]["positions"][pos_name] = summary
                raw[f"{mode}/{pos_name}"] = {k: v.numpy() for k, v in dl.items()}
                for t in table:
                    i = t["state"]
                    wb_table.add_data(name, mode, pos_name, t["lens"], i, t["layer"], t["top"], t["top_wordlike"],
                                      f"{{{s['col'][i].item()}}}", s["dup"][i].item(),
                                      str(s["rows"][i].nonzero().flatten().tolist()),
                                      s["shown"][i].item() if "shown" in s else None,
                                      t["rank_col_digit"], t["rank_dup_digit"], t["digit_0to3_argmax"])
                for lens_name, rows_ in summary.items():
                    for r in rows_:
                        run.log({f"{mode}/{pos_name}/{lens_name}/{k}": v for k, v in r.items()
                                 if isinstance(v, (int, float))} | {"layer": r["layer"]})
                    best = max(rows_[:-1], key=lambda r: r["col_acc_c"])
                    print(f"  {mode:>14} {pos_name:>8} {lens_name:>7}: col best L{best['layer']} "
                          f"{best['col_acc']:.2f} (centred {best['col_acc_c']:.2f}, rolled {best['col_acc_roll']:.2f})"
                          f" | dup best {max(r['dup_acc_c'] for r in rows_[:-1]):.2f}"
                          f" | output layer col {rows_[-1]['col_acc']:.2f}", flush=True)
            res["modes"][mode]["labels"] = {"col": s["col"].tolist(), "dup": s["dup"].tolist(),
                                            "shown": s["shown"].tolist() if "shown" in s else None}
        run.log({"readout/topk": wb_table})
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"readout_{name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        raw_path = Path(LENS) / art / "readout_digit_logits.npz"
        np.savez_compressed(raw_path, **{f"{k}/{ln}": v for k, d in raw.items() for ln, v in d.items()})
        a = wandb.Artifact(f"jlens-readout-{name}", type="jlens-readout",
                           description="digit-token lens logits [state, layer, digit 0-9] per mode/position/lens")
        a.add_file(str(raw_path))
        a.add_file(str(args.out / f"readout_{name}.json"))
        run.log_artifact(a)
        run.finish()
        del model, hf
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

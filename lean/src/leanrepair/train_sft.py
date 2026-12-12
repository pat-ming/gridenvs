"""SFT warm start on scripted one-step repairs, in the token format of leanrepair.play.

Each demonstration is the reference fix (`EDIT <fault>` and the corrected line) for one
instance of the SFT pool, with observation modes spread evenly so the warm start favors
none of them. It teaches the reply format and gives GRPO a nonzero success rate to start
from; `demos.n_episodes` sets how much of the skill it teaches.

    python -m leanrepair.train_sft --config configs/sft.yaml --config configs/models/qwen3-1.7b.yaml
"""

import os
import shutil

from datasets import Dataset
from fbrl.train_sft import init_end_of_reply
from harness import Run, get_config, set_seed
from harness.hf import HarnessCallback
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from leanrepair.instances import sft_pool
from leanrepair.play import ChatFormat, make_env, start


def demo_dataset(cfg: dict, tok) -> tuple[Dataset, dict]:
    demos = cfg["demos"]
    fmt = ChatFormat(tok, **cfg["model"].get("chat_template_kwargs", {}))
    pool = sft_pool()
    assert demos["n_episodes"] <= len(pool), (demos["n_episodes"], len(pool))
    rows, lengths = [], []
    for i, inst in enumerate(pool[: demos["n_episodes"]]):
        mode = demos["modes"][i % len(demos["modes"])]
        env = make_env(mode, cfg["env"]["H"], seed=i)
        e = start(env, inst, fmt)
        text = f"EDIT {inst['fault']}\n{inst['fixed_line'].strip()}"
        reply = tok.encode(text, add_special_tokens=False) + [fmt.end_of_reply]
        # The reference fix was compiled by precheck; the env marks it solved without Lean.
        assert env.propose(text) is not None and env.block == env.good, inst["id"]
        _, reward, done, _ = env.finish({"ok": True})
        assert done and reward == 1.0
        rows.append({"input_ids": e.ids + reply,
                     "assistant_masks": [0] * e.prompt_len + [1] * len(reply)})
        lengths.append(len(e.ids) + len(reply))
    stats = {"episodes": len(rows), "max_tokens": max(lengths),
             "mean_tokens": sum(lengths) / len(lengths)}
    return Dataset.from_list(rows), stats


def main() -> None:
    cfg = get_config("configs/sft.yaml")
    exp = cfg["experiment"]
    set_seed(exp["seed"], deterministic=False)
    with Run(cfg, step_key="train/global_step") as run:
        tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
        dataset, stats = demo_dataset(cfg, tok)
        run.summary.update(stats)
        run.event("demos", **stats)
        sft_args = dict(cfg["sft"])
        assert stats["max_tokens"] <= sft_args["max_length"], stats
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model"]["name"], **sft_args.pop("model_init_kwargs", {})
        )
        end_id, like_id = tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
        if init_end_of_reply(model, end_id, like_id):
            run.event("init_end_of_reply", copied_from="<|endoftext|>")
        args = SFTConfig(
            output_dir=str(run.dir / "checkpoints"),
            run_name=run.dir.name,
            seed=exp["seed"],
            report_to="wandb" if run.wandb else "none",
            **sft_args,
        )
        lora = cfg["model"].get("lora")
        trainer = SFTTrainer(
            model=model,
            args=args,
            train_dataset=dataset,
            processing_class=tok,
            peft_config=LoraConfig(**lora) if lora else None,
            callbacks=[HarnessCallback(run)],
        )
        trainer.train()
        if not trainer.is_world_process_zero():
            return
        # Merged full weights, since GRPO loads the checkpoint into vLLM.
        final = run.dir / "checkpoints" / "final"
        model = trainer.model.merge_and_unload() if lora else trainer.model
        model.save_pretrained(str(final))
        tok.save_pretrained(str(final))
        run.summary["final_checkpoint"] = str(final)
        run.log_model(final)
        if export := exp.get("export"):
            shutil.copytree(final, os.path.expandvars(export), dirs_exist_ok=True)
            run.summary["exported_to"] = os.path.expandvars(export)


if __name__ == "__main__":
    main()

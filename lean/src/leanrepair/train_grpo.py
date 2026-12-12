"""Multi-turn GRPO on Lean proof repair through TRL's `rollout_func`, with the same play
loop as evaluation (leanrepair.play). Env tokens are masked out of the loss. Mirrors
fbrl.train_grpo; everything under `grpo:` goes straight to GRPOConfig.

    python -m leanrepair.train_grpo --config configs/grpo.yaml --config configs/models/qwen3-1.7b.yaml \
        --set env.mode=true --set experiment.seed=0

Several GPUs: launch the same command with `accelerate launch --num_processes N -m
leanrepair.train_grpo ... --set experiment.multi_gpu=true`. The per-device batch is
divided by N, so a step still has the same number of rollouts. cluster/grpo.sbatch does this.
"""

import json
import os
import random

from datasets import Dataset
from fbrl.grid import mode_at
from harness import Run, get_config, set_seed
from harness.hf import HarnessCallback
from peft import LoraConfig
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from leanrepair import verify
from leanrepair.evaluate import evaluate, log_cells, sampling_params
from leanrepair.instances import rl_pool
from leanrepair.play import ChatFormat, episode_row, make_env, play, start, summarize


def instance_dataset(n: int, seed: int) -> tuple[Dataset, dict]:
    """One row per training instance: `n` draws from the GRPO pool, reshuffled by seed
    and cycled if the run needs more than the pool holds. The prompt column carries the
    instance id; the rollout turns it into the real prompt."""
    pool = {r["id"]: r for r in rl_pool()}
    ids = sorted(pool)
    rng = random.Random(seed)
    order = []
    while len(order) < n:
        rng.shuffle(ids)
        order += ids
    return Dataset.from_list([{"prompt": i} for i in order[:n]]), pool


def make_rollout(cfg: dict, run: Run, pool: dict):
    env_cfg, track = cfg["env"], cfg["tracking"]
    chat_kwargs = cfg["model"].get("chat_template_kwargs", {})
    fmt = None

    def rollout(prompts: list[str], trainer) -> dict:
        nonlocal fmt
        from vllm import SamplingParams

        fmt = fmt or ChatFormat(trainer.processing_class, **chat_kwargs)
        step = trainer.state.global_step
        mode = mode_at(env_cfg["mode"], step)
        args = trainer.args
        sampling = SamplingParams(
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
            max_tokens=env_cfg["max_reply_tokens"], stop_token_ids=[fmt.end_of_reply],
            logprobs=0,
        )
        episodes = []
        for i, prompt in enumerate(prompts):
            env = make_env(mode, env_cfg["H"], seed=step * len(prompts) + i)
            episodes.append(start(env, pool[prompt], fmt))
        stats = play(trainer.vllm_generation.llm, fmt, episodes, sampling, env_cfg.get("workers"))

        rows = [{"mode": mode} | episode_row(e) for e in episodes]
        run.log(summarize(rows, args.num_generations) | stats, step=step, prefix="rollout/")
        every = track.get("rollout_table_every", 0)
        sample = 8 if every and step % every == 0 else 0
        run.record("rollouts", rows, step=step, wandb_sample=sample)
        return {
            "prompt_ids": [e.prompt_ids for e in episodes],
            "completion_ids": [e.completion_ids for e in episodes],
            "logprobs": [e.logprobs for e in episodes],
            "env_mask": [e.mask for e in episodes],
            "env_reward": [e.reward for e in episodes],
        }

    return rollout


def env_reward(prompts, completions, env_reward, **kwargs) -> list[float]:
    return env_reward


class PeriodicEval(TrainerCallback):
    """Held-out eval (leanrepair.evaluate) on the trainer's own vLLM engine every N steps.
    Runs on the main process only."""

    def __init__(self, run: Run, cfg: dict):
        self.run, self.cfg, self.trainer = run, cfg, None

    def _eval(self, step: int) -> None:
        t = self.trainer
        if step != t._last_loaded_step:
            t.vllm_generation.sync_weights()
            t._last_loaded_step = step
        ev, env_cfg = self.cfg["eval"], self.cfg["env"]
        fmt = ChatFormat(t.processing_class, **self.cfg["model"].get("chat_template_kwargs", {}))
        sampling = sampling_params(ev, env_cfg["max_reply_tokens"], fmt.end_of_reply)
        cells, rows, _ = evaluate(t.vllm_generation.llm, fmt, ev, sampling, env_cfg.get("workers"))
        log_cells(self.run, cells, step)
        self.run.record("eval_episodes", rows, step=step)

    def on_train_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero and self.cfg["eval"].get("at_start", True):
            self._eval(state.global_step)

    def on_step_end(self, args, state, control, **kwargs):
        every = self.cfg["eval"]["every"]
        if state.is_world_process_zero and every and state.global_step % every == 0:
            self._eval(state.global_step)


def main() -> None:
    cfg = get_config("configs/grpo.yaml")
    exp = cfg["experiment"]
    set_seed(exp["seed"], deterministic=False)
    grpo = dict(cfg["grpo"])
    n_proc = int(os.environ.get("WORLD_SIZE", "1"))
    assert (n_proc > 1) == bool(exp.get("multi_gpu")), (
        f"experiment.multi_gpu={exp.get('multi_gpu')} but {n_proc} process(es) were launched"
    )
    # Keep rollouts per optimizer step fixed whatever the number of GPUs.
    assert grpo["per_device_train_batch_size"] % n_proc == 0, "batch must divide by GPUs"
    grpo["per_device_train_batch_size"] //= n_proc
    with Run(cfg, resume=exp.get("resume"), step_key="train/global_step") as run:
        selftest = verify.selftest()  # every process checks its own Lean before any reward
        run.summary.update(lean_selftest=selftest, processes=n_proc)
        args = GRPOConfig(
            output_dir=str(run.dir / "checkpoints") if run.active else None,
            run_name=run.dir.name if run.active else None,
            seed=exp["seed"],
            report_to="wandb" if run.wandb else "none",
            **grpo,
        )
        rollouts_per_step = (args.per_device_train_batch_size * n_proc
                             * args.gradient_accumulation_steps)
        n_instances = args.max_steps * rollouts_per_step // args.num_generations
        dataset, pool = instance_dataset(n_instances, exp["seed"])
        run.summary.update(rollouts_per_step=rollouts_per_step, train_instances=n_instances,
                           pool=len(pool))
        lora = cfg["model"].get("lora")
        evaluator = PeriodicEval(run, cfg)
        trainer = GRPOTrainer(
            model=cfg["model"]["name"],
            args=args,
            reward_funcs=[env_reward],
            train_dataset=dataset,
            rollout_func=make_rollout(cfg, run, pool),
            peft_config=LoraConfig(**lora) if lora else None,
            callbacks=[HarnessCallback(run), evaluator],
        )
        evaluator.trainer = trainer
        trainer.train(resume_from_checkpoint=exp.get("resume_checkpoint"))
        if not trainer.is_world_process_zero():
            return
        final = run.dir / "checkpoints" / "final"
        trainer.save_model(str(final))
        run.log_model(final)


if __name__ == "__main__":
    main()

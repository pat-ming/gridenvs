"""Shared pieces for the Jacobian-lens scripts (fbrl.jl_timing, fbrl.jl_fit, fbrl.jl_readout)."""

import os
import subprocess

import torch
import transformers

import jlens

ENTITY, PROJECT, GROUP = "cse-5100-fall-2026", "fbrl", "jlens"
CKPT = os.environ.get("CKPT", "checkpoints")
LENS = os.environ.get("LENS", "lenses")
# short name -> W&B model artifact
MODELS = {
    "theta_0": "sft-qwen3-0.6b",
    "theta_A_s0": "grpo_kl0.04_none_s0",
    "theta_C_s0": "grpo_kl0.04_true_s0",
    "theta_D_s0": "grpo_kl0.04_noise_s0",
    "theta_D_s1_kl0.1": "grpo_kl0.1_noise_s1",
    # Qwen3-1.7B (2026-12-11): read these with `--theta0 17_theta_0`
    "17_theta_0": "sft-qwen3-1.7b",
    "17_theta_A_s1": "grpo17_kl0.04_none_s1",
    "17_theta_C_s0": "grpo17_kl0.04_true_s0",
    "17_theta_C_s1": "grpo17_kl0.04_true_s1",
    "17_theta_C_s2": "grpo17_kl0.04_true_s2",
    "17_theta_D_s0": "grpo17_kl0.04_noise_s0",
}


def load(artifact: str):
    """(jlens model, tokenizer, hf model) for a downloaded W&B model artifact, bf16 on the GPU."""
    path = artifact if os.path.isdir(artifact) else os.path.join(CKPT, artifact)
    tok = transformers.AutoTokenizer.from_pretrained(path)
    hf = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda()
    return jlens.from_hf(hf, tok), tok, hf


def gpu_info() -> dict:
    q = "name,memory.total,driver_version"
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True
    ).stdout.strip()
    return {
        "gpu": out,
        "node": os.environ.get("SLURMD_NODENAME"),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
    }


def wandb_run(job_type: str, name: str, config: dict, model_artifact: str | None = None):
    import wandb

    run = wandb.init(
        entity=ENTITY, project=PROJECT, group=GROUP, job_type=job_type, name=name,
        config={**config, **gpu_info()},
    )
    if model_artifact:
        run.use_artifact(f"{ENTITY}/{PROJECT}/{model_artifact}:latest")
    return run

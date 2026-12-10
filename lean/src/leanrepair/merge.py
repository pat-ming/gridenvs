"""Merge the LoRA adapters of finished GRPO runs into full models under models/.

    python -m leanrepair.merge runs/<run>/checkpoints/final=models/<name> [...]

vLLM and the probes load a plain model directory, so the 4B runs (LoRA) are merged once here.
"""
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge(adapter: Path, out: Path) -> None:
    if (out / "config.json").exists():
        print(f"{out}: already merged")
        return
    base = json.loads((adapter / "adapter_config.json").read_text())["base_model_name_or_path"]
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(str(adapter)).save_pretrained(out)
    (out / "merged_from.json").write_text(json.dumps({"adapter": str(adapter), "base": base}))
    print(f"{out}: merged {adapter} onto {base}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        src, dst = arg.split("=")
        merge(Path(src), Path(dst))

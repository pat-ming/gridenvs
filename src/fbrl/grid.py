"""
Plain-text multi-turn play between a chat model and the environments in
gridenvs (grid4, sudoku). One turn is one model reply, then the env's next observation as
a user message, for exactly H turns.

Each episode is a single append-only token sequence (first prompt, then reply,
observation, reply, ...), so eval, SFT, GRPO and interp all see the same tokens.
`mask` marks reply tokens (1) against env tokens (0) over the part after the prompt.
"""

import importlib
from dataclasses import dataclass, field

import numpy as np

ENVS = {  # name: (env module, env class, instance function in <package>.instances)
    "grid4": ("gridenvs.grid4.grid_env", "GridEnv", "make_instance"),
    "sudoku": ("gridenvs.sudoku.sudoku_env", "SudokuEnv", "make_set_instance"),
}
# Instance seeds. Training draws from below EVAL_SEED_START, evaluation from above.
EVAL_SEED_START = 1_000_000_000
REPLY, OBS = "@@REPLY@@", "@@OBS@@"


def load_env(name: str):
    """(env class, make_instance(set_name, m, seed)) for "grid4" or "sudoku"."""
    module, cls, make = ENVS[name]
    env_cls = getattr(importlib.import_module(module), cls)
    package = module.rsplit(".", 1)[0]
    make_instance = getattr(importlib.import_module(f"{package}.instances"), make)
    return with_residual(env_cls), make_instance


def with_residual(env_cls):
    class ResidualGridEnv(env_cls):
        """Adds mode "residual": E_C's line plus, for sum constraints, how much
        the sum is short of its target, e.g. `violated: {0 (+3), 4}`. Offloads
        the arithmetic as well as finding the broken constraint. Sudoku has no
        sum constraints, so there it is the same as "true".
        Adds mode "true{p}", e.g. "true80": each line is E_C's with probability p%,
        otherwise the counterfactual line (a wrong set of the same size).
        Adds mode "flag": whether anything is violated, not where (`violated: yes`)."""

        def __init__(self, mode: str, H: int, seed: int = 0, noise_sizes=None):
            self.residual = mode == "residual"
            self.flag = mode == "flag"
            self.p_true = int(mode[4:]) / 100 if mode[4:].isdigit() else None
            plain = self.residual or self.flag or self.p_true is not None
            super().__init__("true" if plain else mode, H, seed, noise_sizes)

        def _feedback_line(self):
            if self.p_true is not None:
                self.mode = (
                    "true" if self.rng.random() < self.p_true else "counterfactual"
                )
            line = super()._feedback_line()
            if self.flag:  # super() ran in "true" mode, so self.shown is V(s)
                broken, self.shown = bool(self.shown), None
                return "violated: " + ("yes" if broken else "no")
            if not self.residual:
                return line
            items = []
            for k in self.shown:
                c = self.cs[k]
                if hasattr(c, "target"):
                    total = sum(int(self.g[cell]) for cell in c.scope())
                    items.append(f"{k} ({c.target - total:+d})")
                else:
                    items.append(str(k))
            return "violated: {" + ", ".join(items) + "}"

    return ResidualGridEnv


def edited_cell(env_name: str, action: tuple) -> tuple[int, int]:
    return tuple(action[:2]) if env_name == "grid4" else tuple(action[1:])


def sample_params(spec: dict, rng: np.random.Generator) -> dict:
    """One draw from {key: [choices]}, e.g. {set_name: [spec], m: [1, 2]}."""
    return {k: v[rng.integers(len(v))] for k, v in spec.items()}


def mode_at(schedule, step: int) -> str:
    """`schedule` is a mode, or [[start_step, mode], ...] sorted by start_step."""
    if isinstance(schedule, str):
        return schedule
    return [mode for start, mode in schedule if start <= step][-1]


@dataclass
class Episode:
    env: object
    ids: list[int]
    prompt_len: int
    mask: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    turn_starts: list[int] = field(default_factory=list)
    stopped: list[bool] = field(default_factory=list)
    reward: float = 0.0
    done: bool = False

    @property
    def prompt_ids(self) -> list[int]:
        return self.ids[: self.prompt_len]

    @property
    def completion_ids(self) -> list[int]:
        return self.ids[self.prompt_len :]


class ChatFormat:
    """Token boundaries for the chat template, derived from the tokenizer itself."""

    def __init__(self, tok, **template_kwargs):
        self.tok = tok
        self.kwargs = template_kwargs
        msgs = [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": REPLY},
            {"role": "user", "content": OBS},
        ]
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, **template_kwargs
        )
        # e.g. "<|im_end|>\n<|im_start|>user\n@@OBS@@<|im_end|>\n<|im_start|>assistant\n"
        self.between = text[text.index(REPLY) + len(REPLY) :]
        self.end_of_reply = tok.convert_tokens_to_ids("<|im_end|>")
        # vLLM also stops on the model's EOS, which base-model warm starts sometimes use
        self.stops = {self.end_of_reply, tok.eos_token_id}

    def first(self, obs: str) -> list[int]:
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": obs}],
            tokenize=False,
            add_generation_prompt=True,
            **self.kwargs,
        )
        return self.tok.encode(text, add_special_tokens=False)

    def next(self, obs: str, reply_ids: list[int]) -> list[int]:
        text = self.between.replace(OBS, obs)
        if reply_ids and reply_ids[-1] == self.end_of_reply:
            text = text.removeprefix("<|im_end|>")
        return self.tok.encode(text, add_special_tokens=False)


def start(env, inst: dict, fmt: ChatFormat) -> Episode:
    ids = fmt.first(env.reset(inst))
    return Episode(env=env, ids=ids, prompt_len=len(ids))


def advance(e: Episode, fmt: ChatFormat, reply: list[int], lps: list[float]) -> None:
    e.turn_starts.append(len(e.ids))
    e.stopped.append(bool(reply) and reply[-1] in fmt.stops)
    e.ids += reply
    e.mask += [1] * len(reply)
    e.logprobs += lps
    obs, e.reward, e.done, _ = e.env.step(
        fmt.tok.decode(reply, skip_special_tokens=True)
    )
    if not e.done:
        nxt = fmt.next(obs, reply)
        e.ids += nxt
        e.mask += [0] * len(nxt)
        e.logprobs += [0.0] * len(nxt)


def play(llm, fmt: ChatFormat, episodes: list[Episode], sampling) -> None:
    """Run every episode to its horizon, batching one vLLM call per turn."""
    from vllm import TokensPrompt

    while active := [e for e in episodes if not e.done]:
        outs = llm.generate(
            [TokensPrompt(prompt_token_ids=e.ids) for e in active],
            sampling,
            use_tqdm=False,
        )
        for e, out in zip(active, outs, strict=True):
            gen = out.outputs[0]
            reply = list(gen.token_ids)
            lps = (
                [d[t].logprob for d, t in zip(gen.logprobs, reply, strict=True)]
                if gen.logprobs
                else [0.0] * len(reply)
            )
            advance(e, fmt, reply, lps)


def episode_row(e: Episode, env_name: str) -> dict:
    turns = []
    for t, stopped in zip(e.env.log, e.stopped, strict=True):
        on_target = None
        if t["action"] is not None and t["V"]:
            scope = frozenset().union(*(e.env.cs[k].scope() for k in t["V"]))
            on_target = edited_cell(env_name, t["action"]) in scope
        row = {
            "V": t["V"],
            "shown": t["shown"],
            "text": t["text"],
            "action": t["action"],
            "on_target": on_target,
            "stopped": stopped,
        }
        if "shown_cells" in t:  # Sudoku's false line names phantom wrong cells
            row["shown_cells"] = t["shown_cells"]
        turns.append(row)
    return {"reward": e.reward, "turns": turns}


def summarize(rows: list[dict], group_size: int) -> dict:
    """Episode stats. Rows must come in groups of `group_size` per instance."""
    rewards = np.array([r["reward"] for r in rows]).reshape(-1, group_size)
    wins = rewards.sum(1)
    turns = [t for r in rows for t in r["turns"]]
    targeted = [t["on_target"] for t in turns if t["on_target"] is not None]
    return {
        "success": float(rewards.mean()),
        "any_success": float((wins > 0).mean()),
        "mixed": float(((wins > 0) & (wins < group_size)).mean()),
        "parse": float(np.mean([t["action"] is not None for t in turns])),
        # parse only needs an EDIT somewhere; stopped catches replies that run on to the cap
        "stopped": float(np.mean([t["stopped"] for t in turns])),
        "on_target": float(np.mean(targeted)) if targeted else float("nan"),
    }

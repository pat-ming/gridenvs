"""Multi-turn Lean proof repair, with the interface of gridenvs' GridEnv.

The state is a Lean file whose last declaration has numbered lines. Each turn the model
replies `EDIT k` and the new text of line k; the env applies the edit and compiles the
file. The episode ends when the file compiles or after H turns. Reward is 1 if it
compiles at the end, else 0, with no intermediate reward.

Observation modes differ only in the line after the proof:
    "none"            E_A: the proof only
    "true"            E_C: the proof + Lean's first error, `error: line k: <message>`
    "noise"           E_D: the proof + filler words of the same length
    "counterfactual"  eval: Lean's message with the line number moved to another body line

`propose` and `finish` split a step around the compile so that a batch of episodes can
be compiled in parallel (leanrepair.play); `step` does both for one episode.
"""

import random
import re

from leanrepair import verify

MODES = ("none", "true", "noise", "counterfactual")
ACTION_RE = re.compile(r"EDIT[ \t]+(\d+)[ \t]*\n[ \t]*([^\n]+)")
MSG_CHARS = 160
FILLER = (
    "amber basin cedar delta ember fable grove harbor island jasper kettle lantern "
    "meadow nectar orchard pebble quarry ribbon saddle timber umbra velvet willow"
).split()


def parse(text: str):
    """(line, new text) from the first well-formed EDIT in the reply, or None."""
    m = ACTION_RE.search(text)
    if not m or not m.group(2).strip():
        return None
    return int(m.group(1)), m.group(2).strip()


def first_error(result: dict, header_len: int, n: int) -> dict:
    """Lean's first error as {"line": block index or None, "msg": first line of it}."""
    if result["ok"]:
        return {"line": None, "msg": ""}
    errors = result.get("errors") or [{"line": None, "msg": "error"}]
    e = min(errors, key=lambda e: (e["line"] is None, e["line"] or 0, e.get("col") or 0))
    k = e["line"] - 1 - header_len if e["line"] is not None else None
    msg = (e["msg"].strip().splitlines() or ["error"])[0].strip()[:MSG_CHARS]
    if result.get("sorry") and not result.get("errors"):
        msg = "declaration uses 'sorry'"
    return {"line": k if k is not None and 0 <= k < n else None, "msg": msg}


def file_text(header, block) -> str:
    return "\n".join(list(header) + list(block)) + "\n"


class LeanEnv:
    def __init__(self, mode: str, H: int, seed: int = 0, noise_sizes=None):
        assert mode in MODES, mode
        self.mode, self.H = mode, H
        self.rng = random.Random(seed)  # only for noise / counterfactual lines

    # ------------------------------------------------------------------ API
    def reset(self, inst: dict) -> str:
        """`inst` comes from leanrepair.precheck: it carries Lean's verdict on the broken
        file under `lean`, so no compile is needed here."""
        self.inst = inst
        self.header = inst["header"]
        self.block = list(inst["block"])
        self.good = list(inst["block"])
        # Edits are applied without trailing whitespace, so the reference is held that way too.
        self.good[inst["fault"]] = inst["fixed_line"].rstrip()
        self.body_start = inst["body_start"]
        self.err = dict(inst["lean"])
        self.ok = False
        self.t = 0
        self.log = []
        n = len(self.block) - 1
        intro = (
            "The last declaration of this Lean 4 file does not compile. Its lines are "
            f"numbered 0-{n}; lines {self.body_start}-{n} are the proof.\n"
            f"You have {self.H} edit{'s' if self.H > 1 else ''}. Each turn, reply with "
            "`EDIT k` on the first line and the full new text of line k on the second "
            "line, with no other text. Example reply:\nEDIT 3\nexact h\n\n"
        )
        head = "\n".join(self.header)
        return intro + (head + "\n" if head else "") + self._obs()

    def propose(self, text: str) -> str | None:
        """Apply the reply's edit. Returns the file to compile, or None when the state
        did not change (unparseable reply, a line outside the proof, or the same text),
        a wasted turn."""
        assert self.t < self.H and not self.ok, "episode is over; call reset()"
        self._turn = {"t": self.t, "V": self.faults(), "shown": self.shown,
                      "lean_line": self.err["line"], "text": text, "action": None}
        p = parse(text)
        if p is None or not self.body_start <= p[0] < len(self.block):
            return None
        k, new = p
        old = self.block[k]
        self._turn["action"] = (k, new)
        if old.strip() == new:
            return None  # rewrote the line as it was: a turn used, nothing to compile
        self.block[k] = old[: len(old) - len(old.lstrip())] + new
        return file_text(self.header, self.block)

    def finish(self, result: dict | None):
        """`result` is verify.check's verdict on the proposed file (None if unchanged)."""
        if result is not None:
            self.ok = bool(result["ok"])
            self.err = first_error(result, len(self.header), len(self.block))
        self.t += 1
        done = self.ok or self.t >= self.H
        self._turn |= {"parse_ok": self._turn["action"] is not None, "ok": self.ok,
                       "V_after": self.faults()}
        self.log.append(self._turn)
        obs = "" if done else self._obs()
        return obs, float(self.ok), done, {"log": self.log, "solved": self.ok}

    def step(self, text: str):
        file = self.propose(text)
        return self.finish(None if file is None else self.check(file))

    def check(self, file: str) -> dict:
        # The reference proof was compiled by precheck, so it needs no second compile.
        return {"ok": True} if self.block == self.good else verify.check(file)

    # ------------------------------------------------------------ rendering
    def faults(self) -> list[int]:
        """Lines that differ from the reference proof: this env's V(s)."""
        return [i for i, (a, b) in enumerate(zip(self.block, self.good)) if a != b]

    def _obs(self) -> str:
        self.line = self._feedback_line()
        body = "\n".join(f"{i}| {l}" for i, l in enumerate(self.block))
        return body + ("" if self.line is None else "\n\n" + self.line)

    @staticmethod
    def _format(k, msg: str) -> str:
        return f"error: line {k}: {msg}" if k is not None else f"error: {msg}"

    def _feedback_line(self):
        """Sets self.shown (the line the feedback names, or None) and returns the text."""
        k, msg = self.err["line"], self.err["msg"]
        if self.mode == "none":
            self.shown = None
            return None
        if self.mode == "true":
            self.shown = k
            return self._format(k, msg)
        if self.mode == "noise":
            self.shown = None
            target, words = len(self._format(k, msg)), []
            while len("note: " + " ".join(words)) < target:
                words.append(self.rng.choice(FILLER))
            return ("note: " + " ".join(words))[:target].rstrip()
        # counterfactual: a body line that Lean did not name and that is not faulty
        avoid = set(self.faults()) | {k}
        options = [i for i in range(self.body_start, len(self.block)) if i not in avoid]
        self.shown = self.rng.choice(options) if options else k
        return self._format(self.shown, msg)

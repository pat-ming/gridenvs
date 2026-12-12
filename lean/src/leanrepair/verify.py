"""Compile Lean files against the pinned Mathlib in verifier/ (Lean 4.22.0-rc4).

    check(text) -> {"ok": bool, "errors": [{"line", "col", "msg"}], "seconds": float}

A file passes if Lean exits cleanly with no error message and no `sorry`. Results are
cached on disk by the file's hash, so repeated candidates cost nothing.

    python -m leanrepair.verify FILE.lean
"""

import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "verifier"
ELAN_HOME = ROOT / "tools" / "elan"
CACHE = Path(os.environ.get("LEAN_VERIFY_CACHE", ROOT / "data" / "verify_cache"))
TIMEOUT = int(os.environ.get("LEAN_VERIFY_TIMEOUT", "180"))
INFRA_ERRORS = ("object file", "unknown module prefix", "unknown package",
                "failed to read file", "No such file or directory")
_env = None


def _lean_env():
    """(lean binary, environment). Uses the node-local copy from cluster/stage_lean.sh
    when LEAN_BIN and LEAN_PATH are set, else resolves the project copy through lake
    (correct but very slow off project storage)."""
    global _env
    if _env is None:
        if os.environ.get("LEAN_BIN") and os.environ.get("LEAN_PATH"):
            _env = (os.environ["LEAN_BIN"], dict(os.environ))
            return _env
        env = dict(os.environ, ELAN_HOME=str(ELAN_HOME))
        env["PATH"] = f"{ELAN_HOME / 'bin'}:{env['PATH']}"
        out = subprocess.run(["lake", "env", "printenv", "LEAN_PATH"], cwd=PROJECT,
                             env=env, capture_output=True, text=True, check=True)
        env["LEAN_PATH"] = out.stdout.strip()
        lean = subprocess.run(["elan", "which", "lean"], cwd=PROJECT, env=env,
                              capture_output=True, text=True, check=True).stdout.strip()
        _env = (lean, env)
    return _env


def _run(text: str) -> dict:
    lean, env = _lean_env()
    start = time.time()
    with tempfile.TemporaryDirectory(prefix="leanverify-", dir=os.environ.get("LEAN_VERIFY_TMP")) as tmp:
        path = Path(tmp) / "Check.lean"
        path.write_text(text)
        try:
            proc = subprocess.run([lean, "--json", str(path)], cwd=tmp, env=env,
                                  capture_output=True, text=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            return {"ok": False, "errors": [{"line": None, "col": None, "msg": "timeout"}],
                    "seconds": time.time() - start, "timeout": True}
    errors, sorry = [], False
    for line in proc.stdout.splitlines():
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        if m.get("severity") == "error":
            pos = m.get("pos") or {}
            errors.append({"line": pos.get("line"), "col": pos.get("column"),
                           "msg": m.get("data", "")})
        elif "sorry" in m.get("data", ""):
            sorry = True
    if proc.returncode != 0 and not errors:
        errors.append({"line": None, "col": None, "msg": proc.stderr[-500:] or "failed"})
    # A broken install must never look like a failed proof: that would be a silent
    # reward of 0 for every rollout.
    for e in errors:
        if any(s in e["msg"] for s in INFRA_ERRORS):
            raise RuntimeError(f"Lean install problem, not a proof error: {e['msg'][:300]}")
    return {"ok": proc.returncode == 0 and not errors and not sorry, "errors": errors,
            "sorry": sorry, "seconds": round(time.time() - start, 2)}


def check(text: str) -> dict:
    key = hashlib.sha1(text.encode()).hexdigest()
    path = CACHE / key[:2] / f"{key}.json"
    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            pass
    result = _run(text)
    if not result.get("timeout"):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(path)
    return result


def check_many(texts, workers: int | None = None) -> list[dict]:
    workers = workers or max(1, len(os.sched_getaffinity(0)))
    _lean_env()
    with cf.ThreadPoolExecutor(workers) as pool:
        return list(pool.map(check, texts))


def selftest() -> dict:
    """Compile one proof that must pass and one that must fail. Call before any run
    that turns Lean's verdict into a reward."""
    good = "import Mathlib\n\ntheorem selftest (a b : Nat) : a + b = b + a := by\n  omega\n"
    bad = good.replace("omega", "rfl")
    start = time.time()
    g, b = _run(good), _run(bad)
    if not g["ok"] or b["ok"] or not b["errors"]:
        raise RuntimeError(f"Lean selftest failed: good={g} bad={b}")
    return {"good_s": g["seconds"], "bad_s": b["seconds"], "wall_s": round(time.time() - start, 1)}


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        print(json.dumps(selftest()))
        sys.exit(0)
    print(json.dumps(check(Path(sys.argv[1]).read_text()), indent=1))

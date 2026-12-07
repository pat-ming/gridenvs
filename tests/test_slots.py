import numpy as np
import pytest

from fbrl.grid import EVAL_SEED_START, ChatFormat
from fbrl.slots import task


@pytest.fixture(scope="module")
def fmt():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B", local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen3 tokenizer is not cached")
    return ChatFormat(tok, enable_thinking=False)


@pytest.mark.parametrize("set_name", ["distinct", "n4"])
def test_states_point_at_the_one_wrong_cell(fmt, set_name):
    """The interp states' labels agree with the instance: the only solving edit fixes the wrong
    cell, col is its column, and each col_rows prefix ends where that column is chosen."""
    from fbrl.ablate import states

    t = task(set_name)
    s = states(set_name, "none", 16, fmt)
    for i in range(16):
        inst = t.make_instance(set_name, 1, EVAL_SEED_START + i)
        (r,), (c,) = np.nonzero(inst["grid"] != inst["solution"])
        v = inst["solution"][r, c]
        assert [r, c, t.choices("v").index(v)] in s["solves"][i].nonzero().tolist()
        assert s["col"][i] == c
        for row, k in enumerate(s["col_rows"][i].tolist()):
            ids = s["ids"][i, k][s["mask"][i, k].bool()].tolist()
            pre = t.order[: t.order.index("c")]
            want = " ".join([t.verb, *(str({"r": row, "v": v}[x]) for x in pre)]) + " "
            at = t.at("c")
            assert fmt.tok.decode(ids[at - 1 - 2 * len(pre) : at + 1 or None]) == want

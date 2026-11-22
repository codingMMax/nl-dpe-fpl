#!/usr/bin/env python3
"""test_build_seeds.py — the option `build.py run --seeds` (an extra seed of one build, exp.md D27): the parser of the
seed list and the seeds that main hands to run_build. A fake run_build; no VTR, no folder.
Run: python3 tb/test_build_seeds.py  (one line per test, exit 1 on a failure)."""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build  # noqa: E402
import status  # noqa: E402


def rejects(text: str) -> bool:
    try:
        build.seed_list(text)
    except argparse.ArgumentTypeError:
        return True
    return False


def t_seed_list_reads_the_seeds_in_order():
    assert build.seed_list("19") == (19,)
    assert build.seed_list("17,11,13") == (17, 11, 13)                         # the order of the user
    assert build.seed_list(" 19 , 23") == (19, 23)                              # int() takes the spaces


def t_seed_list_rejects_bad_text():
    for bad in ("", ",", "19,", "a", "1.5", "0", "-3", "19,19", "11,13,11", "2**4"):
        assert rejects(bad), bad


def calls(argv: list) -> list:
    seen, keep = [], build.run_build
    build.run_build = lambda v, s, dm, root, seeds=status.SEEDS, dry=False: seen.append((v, s, dm, seeds, dry)) or 0
    try:
        build.main(argv)
    finally:
        build.run_build = keep
    return seen


def t_main_hands_the_seeds_to_run_build():
    assert calls(["run", "dpe", "576", "512x128", "--seeds", "19"]) == [("dpe", "512x128", 576, (19,), False)]
    assert calls(["run", "dpe", "576", "512x128"]) == [("dpe", "512x128", 576, status.SEEDS, False)]   # the default
    assert calls(["run", "dsp", "768", "--seeds", "13,11"]) == [("dsp", status.REF, 768, (13, 11), False)]


def t_main_stops_on_bad_seeds():
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        try:
            calls(["run", "dpe", "576", "512x128", "--seeds", "19,19"])
        except SystemExit as e:
            assert e.code == 2, e.code
        else:
            raise AssertionError("no exit on a repeated seed")
    assert "each one time" in err.getvalue(), err.getvalue()


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("t_")):
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL {name}: {e}")
    sys.exit(1 if fails else 0)

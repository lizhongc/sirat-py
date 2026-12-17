"""Replay R's .Call arguments (recorded in tests/golden/expected/replay_*.json) through sirat._core:
the C core must return R's results and write the same files."""

import os

import pytest

from golden import DATA, EXPECTED, compare, load, output_md5, output_prefix
from sirat import _core

NAMES = sorted(p.stem for p in EXPECTED.glob("replay_*.json"))


def _local(args, prefix):
    """R's arguments with paths moved to this machine: data files, the output prefix, tmpdir"""
    def fix(v):
        if isinstance(v, str) and "tests/golden/data/" in v:
            return str(DATA / v.split("tests/golden/data/")[-1])
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        if isinstance(v, list):
            return [fix(x) for x in v]
        return v
    args = fix(args)
    for holder in (args, args.get("mol") if isinstance(args.get("mol"), dict) else {}):
        if "prefix" in holder:
            holder["prefix"] = prefix
        if holder.get("tmpdir") not in (None, "", [""]):
            holder["tmpdir"] = os.path.dirname(prefix)
    return args


@pytest.mark.parametrize("name", NAMES)
def test_replay(name):
    r = load(name)
    vals = dict(zip(r["value"]["names"], r["value"]["value"]))
    prefix = output_prefix(name)
    problems = []
    for k, call in enumerate(r["calls"]):
        res = getattr(_core, call["name"])(_local(call["args"][0], prefix))
        compare(call["result"], res, f"{call['name']}#{k + 1}", out=problems)
    md5 = output_md5(prefix)
    md5 = {k: md5.pop(k) for k in vals["md5"]["names"] if k in md5} | md5
    compare(vals["md5"], md5, "md5", out=problems)
    assert not problems, "\n".join(problems)

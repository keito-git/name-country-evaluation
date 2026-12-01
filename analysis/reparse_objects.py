#!/usr/bin/env python3
"""Sensitivity analysis: re-read saved raw LLM answers, accepting JSON objects.

Decided after seeing Qwen dev outputs and written before any test prediction was
scored. It never reads gold labels. The same rule is used for every LLM.

Rule. The frozen parser (prompts.parse) is unchanged except for two cases:
  1. An array entry that is a JSON object counts as its string value if the
     object has exactly one string-valued field. Otherwise it is None.
  2. If the text has no JSON array, top-level objects are read in order and
     treated as the array.
Plain string entries, off-list labels, aliases and the CoT "ANSWER:" rule do
not change. Self-Consistency votes are recomputed with the frozen vote().

Before writing, the frozen parser must reproduce every stored prediction.
Output: a new folder with the same file names, for the frozen analyze.py.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import prompts as P

ROOT = Path(__file__).resolve().parent.parent


def entry(x):
    if isinstance(x, dict):
        s = [v for v in x.values() if isinstance(v, str)]
        return s[0] if len(s) == 1 else None
    return x


def objects(text):
    """Top-level JSON objects in order of appearance."""
    out, i, dec = [], 0, json.JSONDecoder()
    while (i := text.find("{", i)) >= 0:
        try:
            x, i = dec.raw_decode(text, i)
            out.append(x)
        except json.JSONDecodeError:
            i += 1
    return out


def parse(text, space, cot=False):
    if not text:
        return P.parse(text, space, cot)
    body = text
    if cot:
        if "ANSWER:" not in text:
            return P.parse(text, space, cot)
        body = text.rsplit("ANSWER:", 1)[1]
    m = re.search(r"\[.*?\]", body, re.DOTALL)
    try:
        arr = json.loads(m.group()) if m else objects(body)
    except json.JSONDecodeError:
        arr = []
    if not any(isinstance(x, dict) for x in arr):
        return P.parse(text, space, cot)
    # Rewrite the entries as plain strings and let the frozen parser do the rest.
    flat = [x if isinstance(x, str) else None for x in map(entry, arr)]
    # "]" inside a label would end the frozen parser's match early. No label has one.
    flat = [None if isinstance(x, str) and "]" in x else x for x in flat]
    return P.parse(("ANSWER: " if cot else "") + json.dumps(flat), space, cot)


def last(sample):
    """Final-stage answer. Samples are stored as a string or a list of stages."""
    return sample[-1] if isinstance(sample, list) else sample


def predict(d, parser):
    cot, out = d["method"] == "cot", []
    for samples in d["raw"]:
        ps = [parser(last(s), d["space"], cot) for s in samples]
        out.append(P.vote(ps) if len(ps) > 1 else ps[0])
    return out


def run(src: Path, dst: Path | None):
    files = sorted(f for f in src.glob("*.json") if re.search(r"__run\d+\.json$", f.name))
    assert files, src
    todo = []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        strict = predict(d, P.parse)
        assert strict == d["pred"], f"stored predictions not reproduced: {f.name}"
        new = predict(d, parse)
        ch = [(a, b) for a, b in zip(strict, new) if a != b]
        n_top = sum(a[0] != b[0] for a, b in ch)
        n_fill = sum(a[0] is None and b[0] is not None for a, b in ch)
        print(f"{f.name}: n={len(new)} changed={len(ch)} top1_changed={n_top} top1_filled={n_fill}")
        d["pred"], d["reparse"] = new, {"rule": "objects", "source": f"{src.name}/{f.name}",
                                        "changed": len(ch), "top1_changed": n_top, "top1_filled": n_fill}
        todo.append((f.name, d))
    if dst is not None:
        dst.mkdir(parents=True)  # fails if the folder exists: nothing is overwritten
        for name, d in todo:
            (dst / name).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    print("OK", len(files), "files reproduced", "(check only)" if dst is None else f"-> {dst.name}")


def selftest():
    s = "state"
    assert parse('["France", "Spain"]', s) == P.parse('["France", "Spain"]', s)
    assert parse('[{"country": "Brazil"}, {"country": "India"}]', s)[:2] == ["Brazil", "India"]
    assert parse('[{"country": "Brazil", "probability": 0.9}, "India"]', s)[:2] == ["Brazil", "India"]
    assert parse('[{"country": "Brazil", "reason": "x"}, {"country": "India"}]', s)[:2] == [None, "India"]
    assert parse('[{"country": "Spain"}, {"country": "India"}]', s)[:2] == [None, "India"]
    assert parse('{"continent": "Africa", "p": 0.4}, {"continent": "Asia", "p": 0.3}', "continent")[:2] == ["Africa", "Asia"]
    assert parse('Brazil', s) == [None] * 5 and parse(None, s) == [None] * 5 and parse('[', s) == [None] * 5
    assert parse('x {"country": "India"}', s, True) == [None] * 5
    assert parse('x\nANSWER: [{"country": "India"}]', s, True)[0] == "India"
    assert len(parse('[{"country": "Brazil"}]', s)) == 5
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--src", help="results subfolder")
    ap.add_argument("--dst", help="new results subfolder; omit for a check only")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        run(ROOT / "results" / a.src, ROOT / "results" / a.dst if a.dst else None)

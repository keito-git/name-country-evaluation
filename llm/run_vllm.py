#!/usr/bin/env python3
"""Open-weight runs of the six strategies with vLLM (Qwen3-32B, thinking off).

Prompts, parser and voting come from prompts.py, shared with the OpenAI runs.
Raw outputs are written once per (split, method, run) as an atomic file, so a
job stopped to yield the GPU resumes at the next unfinished unit. Accuracy is
printed for dev only. Test predictions are scored later by the analysis script.
"""
from __future__ import annotations

import argparse
import json
import os
import zlib
from pathlib import Path

import prompts as P

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen3-32B"
REV = (ROOT / "model_revision.txt").read_text().strip()


def dev_one_per_state(rows):
    seen, out = set(), []
    for r in rows:
        if r["state"] not in seen:
            seen.add(r["state"])
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=list(P.METHODS))
    ap.add_argument("--runs", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--pilot", action="store_true", help="dev only, one name per state, run 1")
    ap.add_argument("--mem", type=float, default=0.85)
    a = ap.parse_args()
    if a.pilot:
        assert a.splits == ["dev"]
        a.runs = [1]
    out = ROOT / "results" / ("qwen3_32b_pilot" if a.pilot else "qwen3_32b")
    out.mkdir(parents=True, exist_ok=True)
    todo = [(s, m, r) for r in a.runs for s in a.splits for m in a.methods
            if not (out / f"{s}__{m}__run{r}.json").exists()]
    if not todo:
        print("ALL DONE")
        return

    from vllm import LLM, SamplingParams
    import vllm
    llm = LLM(MODEL, revision=REV, tokenizer_revision=REV, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=a.mem, enable_prefix_caching=True, seed=0)
    for split, method, run in todo:
        rows = P.load(split)
        if a.pilot:
            rows = dev_one_per_state(rows)
        stages, ns, temp, max_tokens, space = P.METHODS[method]
        units = [(i, j) for i in range(len(rows)) for j in range(ns)]
        prev = [[] for _ in units]
        stats = {"in": 0, "out": 0, "truncated": 0, "think_text": 0}
        for st in range(stages):
            convs = [P.build(method, st, rows[i]["name"], prev[u]) for u, (i, _) in enumerate(units)]
            # A different seed for every request, so runs and samples are independent.
            # top_p and top_k are set explicitly: otherwise vLLM takes them from the
            # model's generation_config, which would differ from the OpenAI runs.
            sp = [SamplingParams(temperature=temp, top_p=1.0, top_k=-1, max_tokens=max_tokens,
                                 seed=zlib.crc32(f"{split}|{method}|{run}|{i}|{j}|{st}".encode()))
                  for i, j in units]
            res = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            assert len(res) == len(units)
            for u, o in enumerate(res):
                c = o.outputs[0]
                prev[u].append(c.text)
                stats["in"] += len(o.prompt_token_ids)
                stats["out"] += len(c.token_ids)
                stats["truncated"] += c.finish_reason != "stop"
                stats["think_text"] += "<think>" in c.text
        parsed = [P.parse(t[-1], space, method == "cot") for t in prev]
        pred = [P.vote(parsed[k * ns:(k + 1) * ns]) if ns > 1 else parsed[k] for k in range(len(rows))]
        stats["first_none"] = sum(p[0] is None for p in parsed)
        stats["entries_none"] = sum(x is None for p in parsed for x in p)
        rec = {"model": MODEL, "revision": REV, "vllm": vllm.__version__, "thinking": False, "split": split,
               "method": method, "run": run, "temperature": temp, "top_p": 1.0, "max_tokens": max_tokens,
               "space": space, "n": len(rows), "names": [r["name"] for r in rows],
               "raw": [prev[k * ns:(k + 1) * ns] for k in range(len(rows))], "pred": pred, "stats": stats}
        path = out / f"{split}__{method}__run{run}.json"
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        tmp.rename(path)
        msg = f"DONE {split} {method} run{run} n={len(rows)} {stats}"
        if split == "dev":
            msg += f" dev_acc={sum(p[0] == r[space] for p, r in zip(pred, rows)) / len(rows):.4f}"
        print(msg, flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()

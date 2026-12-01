#!/usr/bin/env python3
"""OpenAI Batch runner for the pinned gpt-4.1-mini snapshot.

A unit is (split, method, run). Units advance independently: a stage is sent
once the previous stage of that unit has been collected. Files per batch:

  *.input.jsonl   the exact requests
  *.intent.json   written before the batch is created (with its cost upper bound)
  *.batch.json    batch id
  *.output.jsonl / *.errors.jsonl   raw files returned by the API
  *.done.json     token usage and cost

Every batch carries its folder and stem as metadata. If the connection drops
while a batch is created, the batch is looked up by that metadata, and the
script stops if it cannot be found, so nothing is paid for twice. Requests
without an answer (API errors or expiry) are resent at most twice. Answers that
are wrong, off-list or truncated are never resent.

--budget limits (cost so far + upper bounds of open batches + the next one).
Test accuracy is never computed here.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from pathlib import Path

import requests

import prompts as P

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://api.openai.com/v1"
PRICE = (0.20e-6, 0.80e-6)  # official Batch price per token, checked 2026-11-30
CHUNK, RETRIES = 5000, 2
FINAL = ("completed", "expired", "cancelled", "failed")


def api_key() -> str:
    try:
        return os.environ["OPENAI_API_KEY"]
    except KeyError:
        raise SystemExit("Set the OPENAI_API_KEY environment variable") from None


S = requests.Session()
S.headers["Authorization"] = "Bearer " + api_key()


def get(path, **kw):
    """GET is safe to repeat."""
    for k in range(10):
        try:
            r = S.get(BASE + path, timeout=300, **kw)
            if r.status_code == 200:
                return r
            if r.status_code not in (408, 409, 429, 500, 502, 503, 504):
                raise SystemExit(f"GET {path}: HTTP {r.status_code} {r.text[:200]}")
        except requests.RequestException:
            pass
        time.sleep(min(120, 5 * 2 ** k))
    raise SystemExit("GET keeps failing; rerun to resume")


def dump(path: Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.rename(path)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class Runner:
    def __init__(self, out: Path, budget: float):
        self.out, self.budget, self.tag = out, budget, out.name

    def f(self, stem, kind):
        return self.out / f"{stem}.{kind}"

    def committed(self):
        total = 0.0
        for p in self.out.glob("*.intent.json"):
            stem = p.name.removesuffix(".intent.json")
            d = self.f(stem, "done.json")
            total += load(d)["cost"] if d.exists() else load(p)["upper"]
        return total

    def open_batches(self):
        return sum(not self.f(p.name.removesuffix(".batch.json"), "done.json").exists()
                   for p in self.out.glob("*.batch.json"))

    def find_remote(self, stem):
        after = None
        for _ in range(20):
            d = get("/batches", params={"limit": 100, **({"after": after} if after else {})}).json()
            for b in d["data"]:
                if (b.get("metadata") or {}).get("tag") == self.tag and b["metadata"].get("stem") == stem:
                    return b["id"]
            if not d.get("has_more"):
                return None
            after = d["last_id"]
        return None

    def submit(self, stem, reqs) -> bool:
        """Return False when the budget leaves no room right now."""
        if self.f(stem, "batch.json").exists():
            return True
        if self.f(stem, "intent.json").exists():
            bid = self.find_remote(stem)
            if not bid:
                raise SystemExit(f"{stem}: batch creation was interrupted and no batch was found. Check by hand.")
            dump(self.f(stem, "batch.json"), {"id": bid})
            print("recovered", stem, bid, flush=True)
            return True
        chars = sum(len(m["content"]) for r in reqs for m in r["body"]["messages"])
        upper = chars / 3 * PRICE[0] + sum(r["body"]["max_tokens"] for r in reqs) * PRICE[1]
        if self.committed() + upper > self.budget:
            return False
        inp = self.f(stem, "input.jsonl")
        dump(inp, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reqs))
        # An upload costs nothing, so repeating it is harmless.
        for k in range(6):
            try:
                with inp.open("rb") as fh:
                    up = S.post(BASE + "/files", data={"purpose": "batch"},
                                files={"file": (inp.name, fh, "application/jsonl")}, timeout=600)
                if up.status_code == 200:
                    break
                print("upload HTTP", up.status_code, up.text[:200], flush=True)
            except requests.RequestException as e:
                print("upload", type(e).__name__, flush=True)
            time.sleep(min(60, 5 * 2 ** k))
        else:
            raise SystemExit("upload keeps failing; rerun to resume")
        dump(self.f(stem, "intent.json"), {"upper": upper, "n": len(reqs), "file": up.json()["id"]})
        try:
            r = S.post(BASE + "/batches", timeout=120, json={
                "input_file_id": up.json()["id"], "endpoint": "/v1/chat/completions",
                "completion_window": "24h", "metadata": {"tag": self.tag, "stem": stem}})
        except requests.RequestException as e:
            raise SystemExit(f"{stem}: {type(e).__name__} while creating the batch; rerun to look it up")
        if r.status_code == 200:
            dump(self.f(stem, "batch.json"), {"id": r.json()["id"]})
            print(f"submitted {stem} n={len(reqs)} upper=${upper:.3f}", flush=True)
            return True
        if 400 <= r.status_code < 500 and r.status_code != 408:  # rejected: nothing was created
            self.f(stem, "intent.json").rename(self.f(stem, f"rejected{int(time.time())}.json"))
            if r.status_code == 429:
                print(f"{stem}: 429, will try again later: {r.text[:200]}", flush=True)
                return False
        raise SystemExit(f"{stem}: HTTP {r.status_code} {r.text[:300]}")

    def collect(self, stem) -> bool:
        done = self.f(stem, "done.json")
        if done.exists():
            return True
        b = get("/batches/" + load(self.f(stem, "batch.json"))["id"]).json()
        if b["status"] not in FINAL:
            return False
        dump(self.f(stem, "meta.json"), b)
        if b["status"] == "failed":
            msg = json.dumps(b.get("errors"))[:400]
            if "token_limit_exceeded" in msg:  # rejected at validation, so nothing ran
                ts = int(time.time())
                for kind in ("intent.json", "batch.json"):
                    self.f(stem, kind).rename(self.f(stem, f"rejected{ts}.{kind}"))
                print(f"{stem}: queue limit, will resubmit later", flush=True)
                return False
            raise SystemExit(f"{stem}: batch failed: {msg}")
        usage = [0, 0]
        for key, kind in (("output_file_id", "output.jsonl"), ("error_file_id", "errors.jsonl")):
            if b.get(key):
                text = get(f"/files/{b[key]}/content").content.decode("utf-8")
                dump(self.f(stem, kind), text)
                if kind == "output.jsonl":
                    for line in text.split("\n"):
                        if line:
                            u = ((json.loads(line).get("response") or {}).get("body") or {}).get("usage") or {}
                            usage[0] += u.get("prompt_tokens", 0)
                            usage[1] += u.get("completion_tokens", 0)
        cost = usage[0] * PRICE[0] + usage[1] * PRICE[1]
        dump(done, {"status": b["status"], "counts": b.get("request_counts"), "in": usage[0],
                    "out": usage[1], "cost": cost})
        print(f"collected {stem} {b['status']} {b.get('request_counts')} ${cost:.4f}", flush=True)
        return True

    def answers(self, stem):
        res, p = {}, self.f(stem, "output.jsonl")
        if not p.exists():
            return res
        for line in p.read_text(encoding="utf-8").split("\n"):
            if not line:
                continue
            r = json.loads(line)
            resp = r.get("response") or {}
            body = resp.get("body") or {}
            if resp.get("status_code") == 200 and body.get("choices"):
                ch = body["choices"][0]
                if r["custom_id"] in res:
                    raise SystemExit(f"{stem}: duplicate custom_id")
                # A null content (refusal) is an answer. It is scored as missing, not resent.
                res[r["custom_id"]] = (ch["message"].get("content") or "", ch["finish_reason"], body["model"])
        return res


def advance(rn: Runner, split, m, run, limit):
    """Move one unit forward. Return 'done', 'waiting' or 'budget'."""
    final = rn.out / f"FINAL__{split}__{m}__run{run}.json"
    if final.exists():
        return "done"
    rows = P.load(split)[:limit]
    stages, ns, temp, mx, space = P.METHODS[m]
    units = [(i, j) for i in range(len(rows)) for j in range(ns)]
    prev = {u: [] for u in units}
    stat, models = {"truncated": 0, "unanswered": 0, "resent": 0}, set()
    for stg in range(stages):
        reqs = [{"custom_id": f"u{i}-{j}", "method": "POST", "url": "/v1/chat/completions",
                 "body": {"model": P.MODEL, "temperature": temp, "max_tokens": mx,
                          "messages": P.build(m, stg, rows[i]["name"], prev[(i, j)])}}
                for i, j in units if None not in prev[(i, j)]]
        got = {}
        for rd in range(RETRIES + 1):
            pend = [r for r in reqs if r["custom_id"] not in got]
            if not pend:
                break
            if rd:
                stat["resent"] += len(pend)
            chunks = [pend[k:k + CHUNK] for k in range(0, len(pend), CHUNK)]
            stems = [f"{split}__{m}__run{run}__s{stg}__r{rd}__c{c}" for c in range(len(chunks))]
            for stem, ch in zip(stems, chunks):
                if not rn.submit(stem, ch):
                    return "budget"
            if not all([rn.collect(s) for s in stems]):
                return "waiting"
            for s, ch in zip(stems, chunks):
                ans = rn.answers(s)
                assert set(ans) <= {r["custom_id"] for r in ch}, s
                got.update(ans)
        for i, j in units:
            if None in prev[(i, j)]:
                continue
            text, fin, mdl = got.get(f"u{i}-{j}", (None, "unanswered", None))
            prev[(i, j)].append(text)
            stat["truncated"] += fin == "length"
            stat["unanswered"] += text is None
            if mdl:
                models.add(mdl)
    parsed = [P.parse(None if None in prev[u] else prev[u][-1], space, m == "cot") for u in units]
    pred = [P.vote(parsed[k * ns:(k + 1) * ns]) if ns > 1 else parsed[k] for k in range(len(rows))]
    stat["first_none"] = sum(p[0] is None for p in parsed)
    dump(final, {"model": P.MODEL, "returned_models": sorted(models), "split": split, "method": m, "run": run,
                 "temperature": temp, "max_tokens": mx, "space": space, "n": len(rows),
                 "names": [r["name"] for r in rows],
                 "raw": [[prev[(i, j)] for j in range(ns)] for i in range(len(rows))],
                 "pred": pred, "stats": stat})
    msg = f"DONE {split} {m} run{run} n={len(rows)} {stat} {sorted(models)}"
    if split == "dev":
        msg += f" dev_acc={sum(p[0] == r[space] for p, r in zip(pred, rows)) / len(rows):.4f}"
    print(msg, flush=True)
    return "done"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=list(P.METHODS))
    ap.add_argument("--runs", type=int, nargs="+", required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--poll", type=int, default=120)
    a = ap.parse_args()
    if a.limit and a.splits != ["dev"]:
        raise SystemExit("--limit is for dev only")
    out = ROOT / "results" / a.out
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one process per output folder
    except BlockingIOError:
        raise SystemExit("another process is already using this output folder")
    rn = Runner(out, a.budget)
    todo = [(s, m, r) for r in a.runs for s in a.splits for m in a.methods]
    while True:
        state = [advance(rn, s, m, r, a.limit) for s, m, r in todo]
        todo = [t for t, st in zip(todo, state) if st != "done"]
        if not todo:
            break
        if "waiting" not in state and not rn.open_batches():
            raise SystemExit(f"stopped: no batch is open and the next one cannot be submitted "
                             f"(committed ${rn.committed():.2f} of ${a.budget}); {len(todo)} units left")
        time.sleep(a.poll)
    print(f"ALL DONE cost=${rn.committed():.4f}", flush=True)


if __name__ == "__main__":
    main()

"""Prompts, stage logic and output parsing for the six strategies.

Every prompt sent in the study is defined in this file. Each strategy is a list
of stages; stage k sees the raw answers of stages < k for the same name.
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
MODEL = "gpt-4.1-mini-2025-04-14"
TOP_K = 5
SC_SAMPLES = 5
FEWSHOT_SEED = 20261130


def load(split: str) -> list[dict]:
    with open(DATA / f"{split}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


_train = load("train")
S2R = {r["state"]: r["region"] for r in _train}
R2C = {r["region"]: r["continent"] for r in _train}
STATES, REGIONS, CONTINENTS = sorted(S2R), sorted(R2C), sorted(set(R2C.values()))
SPACES = {"state": STATES, "region": REGIONS, "continent": CONTINENTS}
NOUN = {"state": "country of nationality", "region": "region of the country of nationality",
        "continent": "continent of the country of nationality"}


def fewshot_examples() -> list[tuple[str, str]]:
    """One training name per region, drawn with a fixed seed."""
    rng = random.Random(FEWSHOT_SEED)
    out = []
    for reg in REGIONS:
        r = rng.choice(sorted((x["name"], x["state"]) for x in _train if x["region"] == reg))
        out.append(r)
    rng.shuffle(out)
    return out


FEWSHOT = fewshot_examples()


def k_of(space: str) -> int:
    return min(TOP_K, len(SPACES[space]))


def head(space: str) -> str:
    return (f"Predict the {NOUN[space]} of a person from the name alone.\n"
            f"Choose only from this list: {'; '.join(SPACES[space])}.\n")


def fmt(space: str) -> str:
    k = k_of(space)
    return (f"Output only a JSON array of exactly {k} different entries copied from the list, "
            "ordered from most to least likely.")


def direct(space: str) -> str:
    return head(space) + fmt(space)


def few() -> str:
    demo = "\n".join(f"Name: {n} -> {s}" for n, s in FEWSHOT)
    return head("state") + "Examples of names and their correct countries:\n" + demo + "\n" + fmt("state")


COT = (head("state")
       + "Reason step by step: first describe the linguistic features of the name, then the languages and "
         "regions in which it is used, then the most likely countries. Use at most three sentences.\n"
       + f"Then write, on a new line, ANSWER: followed by a JSON array of exactly {TOP_K} different entries "
         "copied from the list, ordered from most to least likely.")
REVIEW = ("Review your answer. Is it correct, and is there a more likely country? "
          "Give your final answer, revised if needed. " + fmt("state"))


def name_turn(name: str) -> dict:
    return {"role": "user", "content": f"Name: {name}"}


def msgs(system: str, name: str) -> list[dict]:
    return [{"role": "system", "content": system}, name_turn(name)]


def build(method: str, stage: int, name: str, prev: list[str]) -> list[dict]:
    if method in ("zero", "zero_t0", "sc"):
        return msgs(direct("state"), name)
    if method in ("direct_region", "direct_continent"):
        return msgs(direct(method.split("_")[1]), name)
    if method == "few":
        return msgs(few(), name)
    if method == "cot":
        return msgs(COT, name)
    if method == "reflect":
        m = msgs(direct("state"), name)
        if stage == 1:
            m += [{"role": "assistant", "content": prev[0]}, {"role": "user", "content": REVIEW}]
        return m
    if method == "l2m":
        # continent -> region -> state, each sub-answer kept in the context
        m = [{"role": "system", "content": "Solve the sub-questions about the person's name one at a time."}]
        for i, sp in enumerate(("continent", "region", "state")[: stage + 1]):
            q = direct(sp) + (f"\nName: {name}" if i == 0
                              else "\nUse the previous answers as guidance. Name: " + name)
            m.append({"role": "user", "content": q})
            if i < stage:
                m.append({"role": "assistant", "content": prev[i]})
        return m
    raise ValueError(method)


METHODS = {  # method: (stages, samples per name, temperature, max_tokens, answer space)
    "zero": (1, 1, 1.0, 100, "state"),
    "few": (1, 1, 1.0, 100, "state"),
    "cot": (1, 1, 1.0, 400, "state"),
    "sc": (1, SC_SAMPLES, 1.0, 100, "state"),
    "l2m": (3, 1, 1.0, 100, "state"),
    "reflect": (2, 1, 1.0, 100, "state"),
    "zero_t0": (1, 1, 0.0, 100, "state"),
    "direct_region": (1, 1, 1.0, 100, "region"),
    "direct_continent": (1, 1, 1.0, 100, "continent"),
}


# Other standard names of the same state. They are matched as whole strings,
# for every model. Fixed on dev, before any test output was scored.
ALIASES = {
    "vietnam": "Viet Nam", "czech republic": "Czechia", "united states of america": "United States",
    "usa": "United States", "uk": "United Kingdom", "great britain": "United Kingdom",
    "russian federation": "Russia", "macedonia": "North Macedonia", "swaziland": "Eswatini",
    "burma": "Myanmar", "the gambia": "Gambia", "the bahamas": "Bahamas", "the netherlands": "Netherlands",
    "uae": "United Arab Emirates", "syrian arab republic": "Syria", "republic of moldova": "Moldova",
    "brunei darussalam": "Brunei",
}
# E5 only: aliases of states outside the 93-state list are dropped (such answers are off-list).
ALIASES = {k: v for k, v in ALIASES.items() if v in STATES}
assert set(ALIASES.values()) <= set(STATES) and not {x.casefold() for x in STATES} & set(ALIASES)


def parse(text: str | None, space: str, cot: bool = False) -> list[str | None]:
    """Strict parser. Off-list entries stay in place as None, so an off-list
    first entry is an error. Labels are never searched for in free text."""
    k = k_of(space)
    if not text:
        return [None] * k
    if cot:
        if "ANSWER:" not in text:
            return [None] * k
        text = text.rsplit("ANSWER:", 1)[1]
    m = re.search(r"\[.*?\]", text, re.DOTALL)
    try:
        arr = json.loads(m.group()) if m else []
    except json.JSONDecodeError:
        arr = []
    low = {s.casefold(): s for s in SPACES[space]}
    if space == "state":
        low.update(ALIASES)
    out = [low.get(x.strip().casefold()) if isinstance(x, str) else None for x in arr[:k]]
    return out + [None] * (k - len(out))


def vote(samples: list[list[str | None]]) -> list[str | None]:
    """Majority vote on rank 1; ties by Borda score, then by first appearance."""
    first = Counter(s[0] for s in samples if s[0])
    borda, order = Counter(), {}
    for s in samples:
        for r, lab in enumerate(s):
            if lab:
                borda[lab] += TOP_K - r
                order.setdefault(lab, len(order))
    ranked = sorted(borda, key=lambda x: (-first[x], -borda[x], order[x]))[:TOP_K]
    return ranked + [None] * (TOP_K - len(ranked))

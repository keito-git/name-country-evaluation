#!/usr/bin/env python3
"""E5 analysis, written before any test prediction was scored.

Question: how do state-level results change when only the 93 states with at
least 500 names are used (93 candidate labels) instead of all 135 states?

Names      : the test names that belong to the 93 states. Both systems are
             scored on these same rows, in the same order.
135 system : predictions of the main experiment, scored as they are. An answer
             outside the 93 states is wrong.
93 system  : neural models retrained on the 93 states; the LLM with a 93-state
             list. A missing or off-list rank-1 answer is wrong for both.
Statistic  : state accuracy averaged over 3 runs, 93 system minus 135 system,
             paired by name.
Test       : two-sided paired sign-flip test, 10,000 draws (perm_test of the
             frozen analyze.py). Holm correction across systems, separately for
             each test set.
Interval   : 95% percentile bootstrap over names, 2,000 resamples.
Reference  : accuracy of the 135 system on all names of the same test set.
A difference also reflects the smaller label set and, for neural models, the
different training data. It does not measure data quality alone.

Every requested system must be complete, or nothing is scored.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

import analyze as A  # unchanged frozen file; only perm_test and holm are used

HERE = Path(__file__).resolve().parent
FROZEN = "ac379481"
NEURAL, SEEDS, RUNS = A.NEURAL, (42, 123, 456), (1, 2, 3)
B, SEED = A.B, A.SEED
SPLITS = ("test_natural", "test_balanced")


def rows_of(root, split):
    with open(root / "data" / f"{split}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def neural_runs(root, model, split, n):
    out = []
    for s in SEEDS:
        p = json.loads((root / "results" / f"neural_{model}_seed{s}.json").read_text())["predictions"][split]
        assert len(p) == n, (model, s, len(p), n)
        out.append([x[0] for x in p])
    return out


def llm_runs(folder, split, names):
    out = []
    for r in RUNS:
        stem = f"{split}__zero__run{r}.json"
        f = next((folder / (pre + stem) for pre in ("FINAL__", "") if (folder / (pre + stem)).exists()), None)
        if f is None:
            raise FileNotFoundError(folder / stem)
        d = json.loads(f.read_text())
        assert d["names"] == names and len(d["pred"]) == len(names), f
        out.append([x[0] for x in d["pred"]])
    return out


def hits(runs, gold):
    """Runs x names matrix of 0/1. None never equals a gold label."""
    return np.array([[p == g for p, g in zip(r, gold)] for r in runs], dtype=float)


def analyze(full, e5, split, llms):
    fr, er = rows_of(full, split), rows_of(e5, split)
    states = {r["state"] for r in rows_of(e5, "train")}
    keep = np.array([r["state"] in states for r in fr])
    assert [r for r, k in zip(fr, keep) if k] == er, "E5 rows differ from the filtered main rows"
    gold_full, gold = [r["state"] for r in fr], [r["state"] for r in er]
    names_full, names = [r["name"] for r in fr], [r["name"] for r in er]

    # Load everything first, so an incomplete set of results is never scored.
    systems = {f"neural:{m}": (neural_runs(full, m, split, len(fr)), neural_runs(e5, m, split, len(er)))
               for m in NEURAL}
    for label, (f135, f93) in llms.items():
        systems[f"{label}:zero"] = (llm_runs(full / "results" / f135, split, names_full),
                                    llm_runs(e5 / "results" / f93, split, names))

    boot = np.random.default_rng(SEED).integers(0, len(er), (B, len(er)))
    res, ps = {}, []
    for i, (name, (r135, r93)) in enumerate(systems.items()):
        h_all = hits(r135, gold_full)
        h135, h93 = h_all[:, keep], hits(r93, gold)
        d = h93.mean(0) - h135.mean(0)
        sub = [[p for p, k in zip(r, keep) if k] for r in r135]
        ps.append(A.perm_test(d, np.random.default_rng([SEED, i])))
        res[name] = {
            "acc_93_system": float(h93.mean()), "acc_93_system_per_run": h93.mean(1).tolist(),
            "acc_135_system_same_names": float(h135.mean()), "acc_135_system_per_run": h135.mean(1).tolist(),
            "diff_93_minus_135": float(d.mean()),
            "diff_ci95_names": np.percentile(d[boot].mean(1), [2.5, 97.5]).tolist(),
            "p": ps[-1],
            "rate_135_answers_outside_93": float(np.mean([p is not None and p not in states for r in sub for p in r])),
            "reference_acc_135_system_all_names": float(h_all.mean())}
    for r, h in zip(res.values(), A.holm(np.array(ps))):
        r["p_holm"] = h
    return {"split": split, "n_same_names": len(er), "n_all_names": len(fr), "n_states": len(states),
            "holm_family_size": len(res), "systems": res}


def selftest():
    """Invented names and labels only. No study data or predictions are read."""
    rng = np.random.default_rng(1)
    st, kept = list("ABCDE"), set("ABC")
    with tempfile.TemporaryDirectory() as t:
        full, e5 = Path(t) / "full", Path(t) / "e5"
        gold = [st[i] for i in rng.integers(0, 5, 400)]
        rows = [(f"n{i}", g) for i, g in enumerate(gold)]
        sub = [r for r in rows if r[1] in kept]
        for root, rs in ((full, rows), (e5, sub)):
            (root / "data").mkdir(parents=True)
            (root / "results" / "z").mkdir(parents=True)
            for sp, x in (("train", [r for r in rs]), ("test_natural", rs)):
                with open(root / "data" / f"{sp}.csv", "w", encoding="utf-8") as f:
                    f.write("name,state\n" + "".join(f"{a},{b}\n" for a, b in x))
            for m in NEURAL:
                for s in SEEDS:
                    # SVM: identical in both systems. Others: the 135 system is wrong
                    # on every A name (it answers E, outside the kept states).
                    pr = [[g if (root == e5 or m == "svm" or g != "A") else "E"] for _, g in rs]
                    (root / "results" / f"neural_{m}_seed{s}.json").write_text(
                        json.dumps({"predictions": {"test_natural": pr}}))
            for r in RUNS:
                # LLM: the 93 system gives no answer for B names.
                pr = [[None if (root == e5 and g == "B") else g] for _, g in rs]
                (root / "results" / "z" / f"test_natural__zero__run{r}.json").write_text(
                    json.dumps({"names": [a for a, _ in rs], "pred": pr}))
        out = analyze(full, e5, "test_natural", {"llm": ("z", "z")})
        s, n = out["systems"], len(sub)
        fa, fb = sum(g == "A" for _, g in sub) / n, sum(g == "B" for _, g in sub) / n
        assert out["n_same_names"] == n and out["holm_family_size"] == 7
        assert s["neural:svm"]["diff_93_minus_135"] == 0 and s["neural:svm"]["p"] == 1.0
        c = s["neural:cnn"]
        assert abs(c["diff_93_minus_135"] - fa) < 1e-12 and abs(c["rate_135_answers_outside_93"] - fa) < 1e-12
        assert c["p_holm"] < 0.01 and c["diff_ci95_names"][0] > 0
        assert abs(c["reference_acc_135_system_all_names"] - (1 - sum(g == "A" for g in gold) / 400)) < 1e-12
        z = s["llm:zero"]
        assert abs(z["diff_93_minus_135"] + fb) < 1e-12 and z["rate_135_answers_outside_93"] == 0
        # Missing results and misaligned names must stop the analysis.
        f = e5 / "results" / "neural_cnn_seed42.json"
        g = f.with_suffix(".hidden")
        f.rename(g)
        try:
            analyze(full, e5, "test_natural", {})
            raise SystemExit("selftest failed: a missing file was accepted")
        except FileNotFoundError:
            g.rename(f)
        p = e5 / "results" / "z" / "test_natural__zero__run2.json"
        d = json.loads(p.read_text())
        d["names"][:2] = d["names"][1::-1]
        p.write_text(json.dumps(d))
        try:
            analyze(full, e5, "test_natural", {"llm": ("z", "z")})
            raise SystemExit("selftest failed: misaligned names were accepted")
        except AssertionError:
            pass
    print("E5 selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--full", type=Path, help="scoring folder of the main analysis (data/ and results/)")
    ap.add_argument("--e5", type=Path, default=HERE.parent)
    ap.add_argument("--llm", nargs="*", default=[], help="label=folder_135,folder_93 (under each results/)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    assert hashlib.sha256((HERE / "analyze.py").read_bytes()).hexdigest().startswith(FROZEN), "analyze.py changed"
    if a.selftest:
        selftest()
    else:
        assert a.full and a.out and a.llm, "--full, --llm and --out are required"
        assert not a.out.exists(), a.out
        llms = {x.split("=")[0]: tuple(x.split("=")[1].split(",")) for x in a.llm}
        # Both test sets must load before anything is written.
        res = {sp: analyze(a.full, a.e5, sp, llms) for sp in SPLITS}
        a.out.write_text(json.dumps(res, indent=1))
        print("saved", a.out)

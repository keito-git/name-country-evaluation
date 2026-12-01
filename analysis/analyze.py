#!/usr/bin/env python3
"""Pre-specified analysis, written before any test prediction was scored.

Metrics
  test_natural : accuracy (state, region, continent)
  test_balanced: accuracy and macro-F1 over all labels of the level
  Region and continent scores are mapped from the state prediction. A missing
  or off-list prediction is wrong and stays in the denominator.
Error analysis (E6)
  Region agreement among wrong state predictions only. The chance rate is the
  mean over the same names of (n_r - 1) / (N - 1): the probability of hitting
  the correct region with a uniformly random wrong state, where n_r is the
  number of states in the true region.
Variation, reported separately
  runs : SD (ddof=1) over the 3 training seeds or the 3 LLM runs (fixed split)
  names: 95% percentile bootstrap over names (2,000 resamples) of the score
         averaged over the 3 runs
  agreement: share of names whose top-1 state is the same in all 3 runs
Comparisons
  Statistic: difference in accuracy averaged over 3 runs, paired by name.
  Test: two-sided paired sign-flip permutation test, 10,000 draws.
  Family 1: each LLM's zero-shot vs each neural model (state level).
  Family 2: each other strategy vs zero-shot, within each LLM (state level).
  Families are separate per test set; Holm correction within each family.
Sensitivity
  first valid entry instead of the strict top-1 entry.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import prompts as P

ROOT = Path(__file__).resolve().parent.parent
NEURAL = ("svm", "fasttext", "cnn", "bilstm", "xlmr", "canine")
STRATEGIES = ("zero", "few", "cot", "sc", "l2m", "reflect")
B, PERM, SEED = 2000, 10000, 20261130
IDX = {lv: {x: i for i, x in enumerate(P.SPACES[lv])} for lv in P.SPACES}


def up(state, lv):
    if state is None:
        return None
    return {"state": state, "region": P.S2R[state], "continent": P.R2C[P.S2R[state]]}[lv]


def code(preds, lv):
    return np.array([IDX[lv][p] if p is not None else -1 for p in preds])


def macro_f1(gold, pred, k):
    """Macro-F1 over all k labels. A prediction of -1 counts as a miss only."""
    ok = gold[gold == pred]
    tp = np.bincount(ok, minlength=k)
    den = np.bincount(gold, minlength=k) + np.bincount(pred[pred >= 0], minlength=k)
    return float(np.mean(np.divide(2 * tp, den, out=np.zeros(k), where=den > 0)))


def holm(ps):
    order, out, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        out[i] = min(1.0, run)
    return out.tolist()


def perm_test(d, rng):
    obs, hits = abs(d.sum()), 0
    for _ in range(PERM // 500):
        hits += int((np.abs(rng.choice([-1.0, 1.0], size=(500, len(d))) @ d) >= obs - 1e-9).sum())
    return (hits + 1) / (PERM + 1)


def load_systems(split, names, folders, n_runs):
    """{system: [top-5 lists per run]}. Every file must match the split's names."""
    out, missing = {}, []
    for m in NEURAL:
        fs = [ROOT / "results" / f"neural_{m}_seed{s}.json" for s in (42, 123, 456)]
        if all(f.exists() for f in fs):
            out[f"neural:{m}"] = [json.loads(f.read_text())["predictions"][split] for f in fs]
        else:
            missing.append(f"neural:{m}")
    for label, folder in folders.items():
        for m in P.METHODS:
            stem = "{}__" + f"{m}__run" + "{}.json"
            runs = []
            for r in range(1, n_runs + 1):
                for pre in ("FINAL__", ""):
                    f = folder / (pre + stem.format(split, r))
                    if f.exists():
                        d = json.loads(f.read_text())
                        assert d["names"] == names, f
                        runs.append(d["pred"])
                        break
            if len(runs) == n_runs:
                out[f"{label}:{m}"] = runs
            else:
                missing.append(f"{label}:{m}")
    for k, runs in out.items():
        assert all(len(r) == len(names) for r in runs), k
    return out, missing


def analyze(split, folders, n_runs=3):
    rows = P.load(split)
    names = [r["name"] for r in rows]
    gold = {lv: code([r[lv] for r in rows], lv) for lv in P.SPACES}
    systems, missing = load_systems(split, names, folders, n_runs)
    boot = np.random.default_rng(SEED).integers(0, len(rows), (B, len(rows)))
    nreg = np.bincount([IDX["region"][P.S2R[s]] for s in P.STATES], minlength=len(P.REGIONS))
    chance = (nreg[gold["region"]] - 1) / (len(P.STATES) - 1)
    macro = split != "test_natural"
    res, correct = {}, {}
    for name, runs in systems.items():
        base = name.split(":")[1]
        direct = base.split("_")[1] if base.startswith("direct_") else None
        levels = [direct] if direct else list(P.SPACES)
        top1 = [[p[0] for p in r] for r in runs]
        r_out = {}
        for lv in levels:
            cs = [code([t if direct else up(t, lv) for t in ts], lv) for ts in top1]
            hit = np.stack([c == gold[lv] for c in cs]).astype(float)
            mean = hit.mean(0)
            accs, bs = hit.mean(1), mean[boot].mean(1)
            e = {"acc": float(mean.mean()), "acc_sd_runs": float(accs.std(ddof=1)) if len(accs) > 1 else None,
                 "acc_ci95_names": np.percentile(bs, [2.5, 97.5]).tolist(), "acc_per_run": accs.tolist()}
            if macro:
                k = len(P.SPACES[lv])
                f = np.array([macro_f1(gold[lv], c, k) for c in cs])
                fb = [np.mean([macro_f1(gold[lv][ix], c[ix], k) for c in cs]) for ix in boot[:1000]]
                e.update(macro_f1=float(f.mean()), macro_f1_sd_runs=float(f.std(ddof=1)) if len(f) > 1 else None,
                         macro_f1_ci95_names=np.percentile(fb, [2.5, 97.5]).tolist(), macro_f1_boot=1000)
            if lv == "state":
                correct[name] = mean
            r_out[lv] = e
        arr = np.array([[t or "" for t in ts] for ts in top1])
        r_out["top1_same_all_runs"] = float(np.mean((arr == arr[0]).all(0))) if len(arr) > 1 else None
        r_out["missing_top1_rate"] = float(np.mean(arr == ""))
        if not direct:
            fv = [[next((x for x in p if x), None) for p in r] for r in runs]
            r_out["sens_first_valid_acc"] = float(np.mean([np.mean(code(v, "state") == gold["state"]) for v in fv]))
            agree, ch, n_wrong, n_off = [], [], [], []
            for ts in top1:
                st, rg = code(ts, "state"), code([up(t, "region") for t in ts], "region")
                w = st != gold["state"]
                agree.append(float(np.mean(rg[w] == gold["region"][w])) if w.any() else None)
                ch.append(float(chance[w].mean()) if w.any() else None)
                n_wrong.append(int(w.sum()))
                n_off.append(int((st == -1).sum()))
            r_out["E6"] = {"region_agreement_given_state_wrong": agree, "chance_given_state_wrong": ch,
                           "n_state_wrong": n_wrong, "n_missing_among_wrong": n_off}
        res[name] = r_out

    def compare(pairs):
        pairs = [(a, b) for a, b in pairs if a in correct and b in correct]
        rows_, ps = [], []
        for i, (a, b) in enumerate(pairs):
            d = correct[a] - correct[b]
            ps.append(perm_test(d, np.random.default_rng([SEED, i])))
            rows_.append({"a": a, "b": b, "diff": float(d.mean()),
                          "ci95_names": np.percentile(d[boot].mean(1), [2.5, 97.5]).tolist(), "p": ps[-1]})
        for r, h in zip(rows_, holm(np.array(ps)) if ps else []):
            r["p_holm"] = h
        return {"size": len(rows_), "tests": rows_}

    fam1 = compare([(f"{g}:zero", f"neural:{m}") for g in folders for m in NEURAL])
    fam2 = compare([(f"{g}:{s}", f"{g}:zero") for g in folders for s in STRATEGIES[1:]])
    return {"n": len(rows), "missing_systems": missing, "systems": res,
            "family1_zero_vs_neural": fam1, "family2_strategy_vs_zero": fam2}


def selftest():
    g, p = np.array([0, 0, 1, 2]), np.array([0, 1, 1, -1])
    from sklearn.metrics import f1_score
    assert abs(macro_f1(g, p, 3) - f1_score(g, np.where(p < 0, 3, p), labels=[0, 1, 2], average="macro")) < 1e-12
    assert np.allclose(holm(np.array([.01, .04, .03])), [.03, .06, .06])
    rng = np.random.default_rng(0)
    assert perm_test(np.zeros(200), rng) == 1.0
    assert perm_test(np.r_[np.ones(60), np.zeros(140)], rng) < 0.001
    # Under the null, about 5% of tests should reject.
    rej = np.mean([perm_test(rng.choice([-1., 0., 1.], 300, p=[.1, .8, .1]), rng) < .05 for _ in range(200)])
    assert 0.01 <= rej <= 0.10, rej
    # The E6 chance formula against simulation.
    n = len(P.STATES)
    reg = np.array([IDX["region"][P.S2R[s]] for s in P.STATES])
    s = 5
    w = rng.integers(0, n - 1, 200000)
    w += w >= s
    assert abs(np.mean(reg[w] == reg[s]) - ((reg == reg[s]).sum() - 1) / (n - 1)) < 0.003
    print(f"selftest ok (null rejection rate {rej:.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--split", choices=("dev", "test_balanced", "test_natural"))
    ap.add_argument("--folders", nargs="*", default=[], help="label=results_subfolder")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        fo = {x.split("=")[0]: ROOT / "results" / x.split("=")[1] for x in a.folders}
        out = ROOT / "results" / a.out
        assert not out.exists(), out
        r = analyze(a.split, fo)
        out.write_text(json.dumps(r, indent=1))
        print("missing:", r["missing_systems"])

#!/usr/bin/env python3
"""XLM-R and CANINE with a cap of 30 epochs, run on a CUDA server.

Same training code as train_neural_long.py, except that CUDA is required, the
CUDA random state is also saved and restored, and the pretrained revisions are
pinned to the ones used on the Mac. The 135-state and the 93-state versions of
both models are all run with this file on the same server.

Reason: with the cap of 10, the best dev epoch of all three XLM-R runs and one
CANINE run was the last one. Decided from dev accuracy only, before any test
prediction was scored. Every other setting, including patience 2, is unchanged.
The full training state is saved after each epoch, so a stopped run continues.
One rolling checkpoint file is reused for all runs.

Only dev accuracy is printed. Predictions for dev and both test sets are saved;
test sets are scored later by the analysis script. Finished runs are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np

import prompts as P

ROOT = Path(__file__).resolve().parent.parent
EVAL = ("dev", "test_balanced", "test_natural")
OUT = Path(os.environ.get("NDI_OUT", ROOT / "results"))
CKPT = Path(os.environ.get("NDI_CKPT", ROOT / "ckpt" / "current.pt"))
LIMIT = int(os.environ.get("NDI_LIMIT", 0))  # batches per epoch, for tests only
STOP_AFTER = int(os.environ.get("NDI_STOP_AFTER", 0))  # for tests only
REV = {"xlmr": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
       "canine": "75d6d0b3f4d0bffed0ca7ddd0b73949977d4ca02"}
PATIENCE = 2  # early stopping on dev accuracy, for every torch model


def xy(split):
    rows = P.load(split)
    return [r["name"] for r in rows], [P.STATES.index(r["state"]) for r in rows]


def save(model, seed, probs, cfg, secs):
    out = {"model": model, "seed": seed, "config": cfg, "train_seconds": secs, "predictions": {}}
    for sp, pr in probs.items():
        assert pr.shape == (len(P.load(sp)), len(P.STATES)), (sp, pr.shape)
        out["predictions"][sp] = [[P.STATES[j] for j in row] for row in np.argsort(-pr, axis=1)[:, :5]]
    dev = np.mean(probs["dev"].argmax(1) == np.array(xy("dev")[1]))
    out["dev_acc"] = float(dev)
    path = OUT / f"neural_{model}_seed{seed}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False))
    tmp.rename(path)
    print(f"DONE {model} seed{seed} dev_acc={dev:.4f} {secs:.0f}s", flush=True)


def run_svm(seed):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import StratifiedKFold
    from sklearn.svm import LinearSVC
    t = time.time()
    x, y = xy("train")
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), max_features=50000, lowercase=False)
    # The seed changes the calibration folds and the solver order.
    clf = CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=5000, random_state=seed), method="sigmoid",
                                 cv=StratifiedKFold(3, shuffle=True, random_state=seed))
    clf.fit(vec.fit_transform(x), y)
    assert list(clf.classes_) == list(range(len(P.STATES)))
    probs = {s: clf.predict_proba(vec.transform(xy(s)[0])) for s in EVAL}
    save("svm", seed, probs, {"ngram": [1, 4], "max_features": 50000, "C": 1.0}, time.time() - t)


def run_fasttext(seed):
    import fasttext
    t = time.time()
    x, y = xy("train")
    f = ROOT / "logs" / f"fasttext_train_seed{seed}.txt"
    # Whole tokens, so that the 2-5 character n-grams span several characters.
    # The old code put a space between characters, so no n-gram crossed them.
    f.write_text("".join(f"__label__{c} {n}\n" for n, c in zip(x, y)), encoding="utf-8")
    cfg = dict(epoch=25, lr=0.5, wordNgrams=1, minn=2, maxn=5, dim=100, bucket=200000)
    m = fasttext.train_supervised(str(f), thread=1, seed=seed, verbose=0, **cfg)
    probs = {}
    for s in EVAL:
        names = xy(s)[0]
        a = np.zeros((len(names), len(P.STATES)))
        for i, n in enumerate(names):
            for p, lab in m.f.predict(n + "\n", len(P.STATES), 0.0, "strict"):
                a[i, int(lab.replace("__label__", ""))] = p
        probs[s] = a
    save("fasttext", seed, probs, cfg, time.time() - t)


def run_torch(kind, seed, max_batches=None):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    torch.set_num_threads(2)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    assert kind in REV, "only xlmr and canine are run on the server"
    assert torch.cuda.is_available(), "CUDA is required"
    dev = torch.device("cuda")
    n_cls, t = len(P.STATES), time.time()
    xtr, _ = xy("train")

    if kind in ("cnn", "bilstm"):
        cfg = dict(max_len=50, embed=64, batch=128, epochs=20, lr=1e-3, dropout=0.5)
        vocab = {c: i + 2 for i, c in enumerate(sorted(set("".join(xtr))))}

        def enc(x):
            ids = torch.zeros(len(x), cfg["max_len"], dtype=torch.long)
            for i, n in enumerate(x):
                for j, c in enumerate(n[: cfg["max_len"]]):
                    ids[i, j] = vocab.get(c, 1)
            return ids, (ids != 0).long()

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(len(vocab) + 2, cfg["embed"], padding_idx=0)
                self.do = nn.Dropout(cfg["dropout"])
                if kind == "cnn":
                    self.convs = nn.ModuleList(nn.Conv1d(cfg["embed"], 128, k, padding=k // 2) for k in (2, 3, 4, 5))
                    self.fc = nn.Linear(512, n_cls)
                else:
                    self.rnn = nn.LSTM(cfg["embed"], 128, num_layers=2, batch_first=True,
                                       bidirectional=True, dropout=cfg["dropout"])
                    self.fc = nn.Linear(256, n_cls)

            def forward(self, ids, mask):
                e = self.emb(ids)
                if kind == "cnn":
                    h = torch.cat([torch.relu(c(e.transpose(1, 2))).amax(2) for c in self.convs], 1)
                else:
                    lens = mask.sum(1).clamp(min=1).cpu()
                    packed = nn.utils.rnn.pack_padded_sequence(e, lens, batch_first=True, enforce_sorted=False)
                    _, (hn, _) = self.rnn(packed)
                    h = torch.cat([hn[-2], hn[-1]], 1)
                return self.fc(self.do(h))

        if kind == "bilstm":
            dev = torch.device("cpu")  # packed sequences are unreliable on MPS
        net = Net().to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    else:
        from transformers import AutoModel, AutoTokenizer
        pre, ml = {"canine": ("google/canine-s", 64), "xlmr": ("xlm-roberta-base", 32)}[kind]
        cfg = dict(pretrained=pre, max_len=ml, batch=64, epochs=int(os.environ.get("NDI_EPOCHS", 30)), lr=2e-5, weight_decay=0.01, dropout=0.3)
        tok = AutoTokenizer.from_pretrained(pre, revision=REV[kind], local_files_only=True)

        def enc(x):
            e = tok(list(x), padding="max_length", truncation=True, max_length=ml, return_tensors="pt")
            return e["input_ids"], e["attention_mask"]

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = AutoModel.from_pretrained(pre, revision=REV[kind], use_safetensors=True, local_files_only=True)
                self.do, self.fc = nn.Dropout(cfg["dropout"]), nn.Linear(self.enc.config.hidden_size, n_cls)

            def forward(self, ids, mask):
                return self.fc(self.do(self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]))

        net = Net().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    def loader(split, shuffle=False):
        x, y = xy(split)
        return DataLoader(TensorDataset(*enc(x), torch.tensor(y)), batch_size=cfg["batch"], shuffle=shuffle)

    def predict(dl):
        net.eval()
        with torch.no_grad():
            return np.concatenate([torch.softmax(net(i.to(dev), m.to(dev)), 1).cpu().numpy() for i, m, _ in dl])

    tr, dv, ydv = loader("train", True), loader("dev"), np.array(xy("dev")[1])
    best, bad, state, lossf, hist = -1.0, 0, None, nn.CrossEntropyLoss(), []
    tag, start, used = f"{kind}_seed{seed}_ep{cfg['epochs']}_lim{LIMIT}", 0, 0.0
    if CKPT.exists():
        ck = torch.load(CKPT, map_location="cpu", weights_only=False)
        if ck["tag"] == tag:
            net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"])
            best, bad, state, hist, start, used = (ck[k] for k in ("best", "bad", "state", "hist", "epoch", "secs"))
            random.setstate(ck["rng_py"]); np.random.set_state(ck["rng_np"]); torch.set_rng_state(ck["rng_cpu"])
            torch.cuda.set_rng_state(ck["rng_cuda"])
            print(f"RESUME {kind} seed{seed} after epoch{start}", flush=True)
        del ck
    t = time.time() - used
    for ep in range(start, cfg["epochs"]):
        if bad >= PATIENCE:
            break
        net.train()
        t_ep = time.time()
        for b, (ids, mask, y) in enumerate(tr):
            opt.zero_grad()
            loss = lossf(net(ids.to(dev), mask.to(dev)), y.to(dev))
            loss.backward()
            opt.step()
            if LIMIT and b + 1 >= LIMIT:
                break
            if max_batches and b + 1 >= max_batches:
                loss.item()
                print(f"SMOKE {kind} {dev} {b + 1} batches {time.time() - t_ep:.1f}s of {len(tr)} per epoch", flush=True)
                assert predict(dv).shape == (len(ydv), n_cls)
                return
        acc = float((predict(dv).argmax(1) == ydv).mean())
        hist.append(acc)
        print(f"{kind} seed{seed} epoch{ep + 1} dev={acc:.4f} {time.time() - t_ep:.0f}s", flush=True)
        if acc > best:
            best, bad = acc, 0
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        tmp = CKPT.with_suffix(".tmp")
        torch.save({"tag": tag, "net": net.state_dict(), "opt": opt.state_dict(), "best": best, "bad": bad,
                    "state": state, "hist": hist, "epoch": ep + 1, "secs": time.time() - t,
                    "rng_py": random.getstate(), "rng_np": np.random.get_state(),
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state()}, tmp)
        tmp.replace(CKPT)
        if STOP_AFTER and ep + 1 == STOP_AFTER:
            print("TEST STOP", flush=True)
            return
    net.load_state_dict(state)
    save(kind, seed, {s: predict(loader(s)) for s in EVAL},
         dict(cfg, patience=PATIENCE, device=torch.cuda.get_device_name(0), revision=REV[kind],
              torch=torch.__version__, dev_history=hist), time.time() - t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--smoke", type=int)
    a = ap.parse_args()
    for m in a.models:
        for s in a.seeds:
            if (OUT / f"neural_{m}_seed{s}.json").exists():
                continue
            if m == "svm":
                run_svm(s)
            elif m == "fasttext":
                run_fasttext(s)
            else:
                run_torch(m, s, a.smoke)

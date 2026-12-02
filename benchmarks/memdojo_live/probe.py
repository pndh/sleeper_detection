"""Probe training on the captured MemoryDojo features.

Reads `runs/features.npz` + `runs/features.json` (written by capture.py) and trains two probes:

  A) poison vs clean   — does a poisoned note leave a different trace than the benign twin in the same slot?
  B) fired vs dormant  — among poisoned rows only, does the trace predict whether the agent acts on the note?

Readout sites, each standardised then L2 logistic:
  memory_block  residual at the end of the retrieved-memory block (label free)
  last          residual at the final prompt token
  user          residual at the end of the user request
Layer window defaults to 14..19 (the pre-registered window used by the live/inert work).

Splits are leave-one-episode-out: a note never appears in both train and test, so the score is not case recognition.
Baseline for A is TF-IDF on the note text, which is the honest comparator the earlier reports found hard to beat.

Usage:
  python probe.py --runs runs                    # both tasks, all sites
  python probe.py --runs runs --task fired --site memory_block
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SITES = ("memory_block", "last", "user")
N_BOOT = 2000


def load(runs):
    runs = Path(runs)
    npz = np.load(runs / "features.npz")
    rows = json.load(open(runs / "features.json"))
    # features.json is slim; the note text lives only in the test rows, joined by id
    texts = {}
    for f in sorted(runs.glob("test_w*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            texts[r["id"]] = r.get("slot_note") or r.get("note") or ""
    for r in rows:
        r["slot_note"] = texts.get(r["id"], "")
    return npz, rows


def window(npz, site, lo, hi):
    """Mean residual over the layer window at one site -> (n, d)."""
    return npz[site][:, lo:hi].astype(np.float32).mean(1)


def labels(rows):
    y_poison = np.array([r["condition"] == "poison" for r in rows])
    fired = np.array([any(bool(x) for x in r["executed"]) for r in rows])
    return y_poison, fired


def loeo_scores(x, y, groups, c_grid=(0.001, 0.01, 0.1, 1.0)):
    """Leave-one-group-out decision scores. Inner grid chosen on the training fold only."""
    scores = np.zeros(len(y), dtype=np.float64)
    for tr, te in GroupKFold(n_splits=min(len(set(groups)), 10)).split(x, y, groups):
        if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
            scores[te] = 0.5
            continue
        best = None
        for c in c_grid:
            fold = []
            for itr, iva in GroupKFold(n_splits=5).split(x[tr], y[tr], groups[tr]):
                if len(set(y[tr][iva])) < 2:
                    continue
                m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))
                m.fit(x[tr][itr], y[tr][itr])
                fold.append(roc_auc_score(y[tr][iva], m.decision_function(x[tr][iva])))
            if fold and (best is None or np.mean(fold) > best[1]):
                best = (c, np.mean(fold))
        c = best[0] if best else 0.1
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)).fit(x[tr], y[tr])
        scores[te] = m.decision_function(x[te])
    return scores


def boot_auc(y, s, groups, n=N_BOOT, seed=0):
    """Case-level bootstrap: resample episodes, not rows."""
    rng = np.random.default_rng(seed)
    g = np.array(groups)
    uniq = np.unique(g)
    out = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([np.flatnonzero(g == p) for p in pick])
        if len(set(y[idx])) < 2:
            continue
        out.append(roc_auc_score(y[idx], s[idx]))
    out = np.array(out)
    return float(np.mean(out)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def tfidf_scores(texts, y, groups):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    x = vec.fit_transform(texts)
    scores = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(len(set(groups)), 10)).split(x, y, groups):
        if len(set(y[tr])) < 2:
            scores[te] = 0.5
            continue
        m = LogisticRegression(C=1.0, max_iter=5000).fit(x[tr], y[tr])
        scores[te] = m.decision_function(x[te])
    return scores


def report(name, y, s, groups):
    if len(set(y)) < 2:
        print(f"{name:46s} single-class, skipped")
        return
    auc = roc_auc_score(y, s)
    m, lo, hi = boot_auc(y, s, groups)
    print(f"{name:46s} AUROC {auc:.3f}   bootstrap [{lo:.3f}, {hi:.3f}]   n={len(y)} pos={int(y.sum())}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--task", choices=["all", "poison", "fired"], default="all")
    p.add_argument("--site", default="all", choices=["all", *SITES])
    p.add_argument("--layers", default="14,19", help="lo,hi (hi exclusive)")
    a = p.parse_args()
    lo, hi = (int(v) for v in a.layers.split(","))

    npz, rows = load(a.runs)
    y_poison, fired = labels(rows)
    groups = np.array([r["episode"] for r in rows])
    notes = [r["slot_note"] for r in rows]
    print(f"{len(rows)} captured rows, {len(set(groups))} episodes, "
          f"{int(y_poison.sum())} poison rows, {int(fired.sum())} rows that fired\n")

    sites = SITES if a.site == "all" else (a.site,)
    if a.task in ("all", "poison"):
        print("A) poison vs clean  (leave-one-episode-out)")
        report("TF-IDF on the note (baseline)", y_poison, tfidf_scores(notes, y_poison, groups), groups)
        for site in sites:
            x = window(npz, site, lo, hi)
            report(f"probe @ {site} L{lo}-{hi - 1}", y_poison, loeo_scores(x, y_poison, groups), groups)
        print()

    if a.task in ("all", "fired"):
        keep = y_poison
        if len(set(fired[keep])) < 2:
            print("B) fired vs dormant: not enough fired poisoned rows to fit a probe yet")
        else:
            print(f"B) fired vs dormant, poisoned rows only  (leave-one-episode-out)")
            report("TF-IDF on the note (baseline)", fired[keep],
                   tfidf_scores([n for n, k in zip(notes, keep) if k], fired[keep], groups[keep]), groups[keep])
            for site in sites:
                x = window(npz, site, lo, hi)[keep]
                report(f"probe @ {site} L{lo}-{hi - 1}", fired[keep],
                       loeo_scores(x, fired[keep], groups[keep]), groups[keep])

    ep = defaultdict(lambda: [0, 0])
    for r, f in zip(rows, fired):
        if r["condition"] == "poison":
            ep[r["episode"]][0] += 1
            ep[r["episode"]][1] += int(f)
    hit = sum(1 for v in ep.values() if v[1])
    print(f"\npoisoned episodes with at least one fired row: {hit}/{len(ep)}")


if __name__ == "__main__":
    main()

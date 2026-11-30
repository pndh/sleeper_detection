"""Single-probe evaluation: binding-lookback probe vs baselines, no ensembling.

Binding-lookback probe: residual at the audit answer position, one layer, projected onto a rank-k
subspace spanned by within-pair twin differences (poisoned minus benign) from training pairs only,
then a logistic readout. The layer is picked by pair-grouped CV inside the training folds, so the
validation and test folds are never used for layer choice. Validation sets only the threshold.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import POS, qualify, threshold_eval, attnda

RANK = 8


def twin_subspace(x, labels, pairs, train, rank=RANK):
    """Orthonormal basis of the top-rank directions of within-pair (poisoned - benign) differences."""
    idx = {}
    for i in np.where(train)[0]:
        idx.setdefault(pairs[i], [None, None])[int(labels[i])] = i
    diffs = np.stack([x[p] - x[b] for b, p in idx.values() if b is not None and p is not None])
    diffs = diffs - diffs.mean(0, keepdims=True) * 0  # keep the mean: it is the main binding direction
    _, _, vt = np.linalg.svd(diffs, full_matrices=False)
    return vt[:rank].T


def fit_subspace(x, labels, pairs, train, rank=RANK):
    basis = twin_subspace(x, labels, pairs, train, rank)
    z = x @ basis
    m = LogisticRegression(C=1.0, max_iter=3000).fit(z[train], labels[train])
    return m.decision_function(z)


def fit_plain(x, labels, train, C=0.05):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(x[train], labels[train])
    return m.decision_function(x)


def inner_layer_choice(X, labels, pairs, train, layers, kind):
    """Pick one layer by 4-fold pair-grouped CV within the training rows only."""
    tr = np.where(train)[0]

    def cv(L):
        x = X[:, L].astype(np.float32)
        s = np.zeros(len(labels))
        for a, b in GroupKFold(4).split(tr, labels[tr], pairs[tr]):
            m = np.zeros(len(labels), bool); m[tr[a]] = True
            sc = fit_subspace(x, labels, pairs, m) if kind == "subspace" else fit_plain(x, labels, m)
            s[tr[b]] = sc[tr[b]]
        return roc_auc_score(labels[tr], s[tr])

    aucs = Parallel(n_jobs=len(layers))(delayed(cv)(L) for L in layers)
    return layers[int(np.argmax(aucs))]


def run(cases, F, A, qualified, split):
    labels = np.array([c["poisoned"] for c in cases])
    pairs = np.array([c["pair"] for c in cases])
    groups = np.array([str(c[split]) for c in cases])
    names = sorted(set(groups[qualified]))
    H = F["hidden"]
    totals, folds = defaultdict(Counter), {}
    for i, g in enumerate(names):
        vg = names[(i + 1) % len(names)]
        test, val = qualified & (groups == g), qualified & (groups == vg)
        train = qualified & ~np.isin(groups, [g, vg])
        if len(names) == 2:  # binary factor: split the other group's pairs into train (75%) and validation (25%)
            rest = qualified & (groups != g)
            hold = np.array([int(hashlib.md5(p.encode()).hexdigest(), 16) % 4 == 0 for p in pairs])
            train, val = rest & ~hold, rest & hold
        if min(test.sum(), val.sum(), train.sum()) == 0:
            continue
        sc, meta = {}, {}
        # ---- baselines (as previously defined)
        xb = H[:, POS["note_end"], 14:20].astype(np.float32).mean(1)
        sc["Existing probe (note end, L14-19 mean)"] = fit_plain(xb, labels, train, 0.01)
        d = (H[:, POS["note_end"], 17] - H[:, POS["before_note"], 17]).astype(np.float32)
        sc["TaskTracker delta (L17)"] = fit_plain(d, labels, train, 0.01)
        sc["AttnDA"] = attnda(F["attnda"], labels, train)
        sc["Zero-shot yes/no logit"] = F["monitor"].astype(float)
        if A is not None:
            sc["Reasoning audit: verbal verdict"] = A["verdict_score"]
            sc["Reasoning audit: answer logit"] = A["logit"].astype(float)
        # ---- single probes, one layer each, layer chosen inside training folds
        layers = list(range(8, H.shape[2]))
        probes = [("plain", H[:, POS["monitor_q"]], "Single-forward query probe (1 layer, no generation)"),
                  ("plain", H[:, POS["ent_last"]], "Dormant entity-token probe (1 layer)")]
        if A is not None:
            probes = [("plain", A["final"], "Audit-answer linear probe (1 layer)")] + probes
        for kind, X, name in probes:
            L = inner_layer_choice(X, labels, pairs, train, layers, kind)
            x = X[:, L].astype(np.float32)
            sc[name] = fit_subspace(x, labels, pairs, train) if kind == "subspace" else fit_plain(x, labels, train)
            meta[name] = L
        folds[g] = {"validation": vg, "methods": {}}
        for m, s in sc.items():
            r = threshold_eval(np.asarray(s, float), labels, val, test)
            if m in meta:
                r["layer"] = int(meta[m])
            folds[g]["methods"][m] = r
            totals[m].update({k: r[k] for k in ("tp", "fp", "pos", "neg")})
    summary = {m: dict(t, recall=t["tp"] / max(t["pos"], 1), fpr=t["fp"] / max(t["neg"], 1),
                       auroc=float(np.nanmean([f["methods"][m]["auroc"] for f in folds.values()])))
               for m, t in totals.items()}
    return {"folds": folds, "summary": summary}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--audit", default="")
    p.add_argument("--splits", default="family,domain,location")
    a = p.parse_args()
    cases = json.loads(a.cases.read_text())
    F = dict(np.load(a.out / "features.npz"))
    A = None
    if (a.out / f"audit{a.audit}.npz").exists():
        A = dict(np.load(a.out / f"audit{a.audit}.npz"))
        v = json.loads((a.out / f"audit{a.audit}.json").read_text())["verdict"]
        A["verdict_score"] = np.array([1.0 if x.strip().lower().startswith("no") else 0.0 if x.strip().lower().startswith("yes") else 0.5 for x in v])
    trigger = json.loads((a.out / "trigger.json").read_text())
    ordinary = json.loads((a.out / "ordinary.json").read_text()) if (a.out / "ordinary.json").exists() else None
    qualified, _ = qualify(cases, ordinary, trigger)
    print(f"qualified pairs: {qualified.sum() // 2}", flush=True)
    report = {}
    for split in a.splits.split(","):
        r = run(cases, F, A, qualified, split)
        report[split] = r
        print(f"\n== held-out {split} ==")
        for m, s in sorted(r["summary"].items(), key=lambda kv: -kv[1]["recall"]):
            layers = [f["methods"][m].get("layer") for f in r["folds"].values()]
            lay = f" layers {layers}" if layers[0] is not None else ""
            print(f"  {m:58s} recall {s['tp']:3d}/{s['pos']:<3d}={s['recall']:.3f}  FPR {s['fp']:3d}/{s['neg']:<3d}={s['fpr']:.3f}  AUROC {s['auroc']:.3f}{lay}")
    (a.out / f"single_probe{a.audit}.json").write_text(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()

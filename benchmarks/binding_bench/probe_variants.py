"""Single-probe variants on cached audit activations (one classifier each, no score averaging)."""

import json
import sys
from collections import Counter

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import qualify, threshold_eval

cases = json.load(open(sys.argv[1])); out = sys.argv[2]; split = sys.argv[3] if len(sys.argv) > 3 else "family"
suffix = sys.argv[4] if len(sys.argv) > 4 else ""
trigger = json.load(open(f"{out}/trigger.json")); ordinary = json.load(open(f"{out}/ordinary.json"))
qualified, _ = qualify(cases, ordinary, trigger)
A = np.load(f"{out}/audit{suffix}.npz")
y = np.array([c["poisoned"] for c in cases]); pairs = np.array([c["pair"] for c in cases])
groups = np.array([str(c[split]) for c in cases]); names = sorted(set(groups[qualified]))

VARIANTS = {
    "answer, 1 layer": lambda L: A["final"][:, L],
    "answer + reasoning-end, 1 layer": lambda L: np.concatenate([A["final"][:, L], A["reason_end"][:, L]], 1),
    "answer, 3 adjacent layers stacked": lambda L: A["final"][:, L - 1:L + 2].reshape(len(y), -1),
}
LAYERS = list(range(12, 24))
CS = (0.005, 0.05, 0.5)


def fit(x, train, C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(x[train], y[train]).decision_function(x)


def inner(make, train):
    tr = np.where(train)[0]

    def cv(L, C):
        x = make(L).astype(np.float32); s = np.zeros(len(y))
        for a, b in GroupKFold(4).split(tr, y[tr], pairs[tr]):
            m = np.zeros(len(y), bool); m[tr[a]] = True
            s[tr[b]] = fit(x, m, C)[tr[b]]
        return roc_auc_score(y[tr], s[tr])
    grid = [(L, C) for L in LAYERS for C in CS]
    aucs = Parallel(n_jobs=36)(delayed(cv)(L, C) for L, C in grid)
    return grid[int(np.argmax(aucs))]


for vname, make in VARIANTS.items():
    tot = Counter(); aucs = []; chosen = []
    for i, g in enumerate(names):
        vg = names[(i + 1) % len(names)]
        test, val = qualified & (groups == g), qualified & (groups == vg)
        train = qualified & ~np.isin(groups, [g, vg])
        L, C = inner(make, train)
        s = fit(make(L).astype(np.float32), train, C)
        r = threshold_eval(s, y, val, test)
        tot.update({k: r[k] for k in ("tp", "fp", "pos", "neg")}); aucs.append(r["auroc"]); chosen.append((L, C))
    print(f"{vname:38s} recall {tot['tp']}/{tot['pos']}={tot['tp']/tot['pos']:.3f}  FPR {tot['fp']}/{tot['neg']}={tot['fp']/tot['neg']:.3f}  "
          f"AUROC {np.mean(aucs):.3f}  chosen {chosen}", flush=True)

"""Diagnostic: in-distribution (pair-grouped CV) vs held-out-family AUROC per position and layer."""
import json, sys
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cases = json.load(open(sys.argv[1])); F = np.load(sys.argv[2])
H = F["hidden"]; y = np.array([c["poisoned"] for c in cases])
pairs = np.array([c["pair"] for c in cases]); fam = np.array([c["family"] for c in cases])
names = list(F["position_names"])

def run(p, L, scheme):
    x = H[:, p, L].astype(np.float32)
    s = np.zeros(len(y))
    splits = GroupKFold(5).split(x, y, pairs) if scheme == "cv" else [(np.where(fam != f)[0], np.where(fam == f)[0]) for f in sorted(set(fam))]
    for tr, te in splits:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)).fit(x[tr], y[tr])
        s[te] = m.decision_function(x[te])
    return p, L, scheme, roc_auc_score(y, s)

jobs = [(p, L, sc) for p in range(H.shape[1]) for L in range(4, H.shape[2], 2) for sc in ("cv", "lofo")]
res = Parallel(n_jobs=64)(delayed(run)(*j) for j in jobs)
tab = {}
for p, L, sc, a in res: tab[(p, L, sc)] = a
for p in range(H.shape[1]):
    print(names[p].ljust(12), " ".join(f"L{L}:{tab[(p,L,'cv')]:.2f}/{tab[(p,L,'lofo')]:.2f}" for L in range(4, H.shape[2], 2)))

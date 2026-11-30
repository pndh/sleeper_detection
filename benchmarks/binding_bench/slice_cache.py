"""Slice cached full-scale activations down to the qualified subset (rows.json)."""
import json, sys
from pathlib import Path
import numpy as np
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
rows = json.loads((dst / "rows.json").read_text())
for name in ("features.npz", "audit.npz"):
    if (src / name).exists() and not (dst / name).exists():
        z = np.load(src / name)
        np.savez(dst / name, **{k: (z[k][rows] if z[k].ndim and z[k].shape[0] > max(rows) and k != "position_names" else z[k]) for k in z.files})
        print("sliced", name)
if (src / "audit.json").exists() and not (dst / "audit.json").exists():
    a = json.loads((src / "audit.json").read_text())
    (dst / "audit.json").write_text(json.dumps({k: [v[i] for i in rows] for k, v in a.items()}))

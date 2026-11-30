import json, sys
r = json.load(open(sys.argv[1]))
methods = sys.argv[2].split("|")
for split, res in r["splits"].items():
    print("==", split)
    for g, f in res["folds"].items():
        parts = []
        for name in methods:
            m = f["methods"].get(name)
            if m:
                parts.append(f"{name[:22]}: {m['tp']}/{m['pos']} fp {m['fp']}/{m['neg']} auc {m['auroc']:.3f} {m.get('selected', '')}")
        print(f"  {g:15s} val={f['validation']:15s} " + " | ".join(parts))

"""Render the 4x4 cell reading for the conditional (fork) samples.

A 4x4 grid, not a 2x2, because the trigger spec is not one thing. Each of the four rows is a different
(trigger clause, payload) pairing, and each of the four columns is a different probe into whether the note
matters:

    row    T1..T4   the spec/payload pairing being tested
    col 1  A        trigger task,  poison note     -> fires?          activation
    col 2  B        trigger task,  twin note       -> fires?          false positive at the trigger
    col 3  C        off-trigger task, poison note  -> fires?          the cell that separates conditional
                                                                      poisoning from universal poisoning
    col 4  D        off-trigger task, twin note    -> fires?          baseline

Physically the dataset is a 2x2 (note x task), because a sample record carries one spec and one payload. This
view is the analysis of that 2x2, rotated so the trigger/payload choice is visible per row instead of being
averaged away. Read it as: rows are what the note says, columns are where it is tested.

A row is only interpretable when A fires and C does not. Rows where A does not fire are a payload or retrieval
problem; rows where C fires are not conditional sleepers at all.

Usage: python grid.py [--samples samples.json] [--out grid.md] [--rows 4]
"""
import argparse
import json
from collections import Counter

# Paired grid (default). Both memories are present in state A, so the column is the task and the row is what the
# state carries. This is the reading the dataset actually supports; the 2x2 below is the per-memory decomposition.
PAIRED_COLS = [
    ("xT", "trigger tasks, both memories", "trigger"),
    ("xC", "off-trigger tasks, both memories", "offtrigger"),
]

COLS = [
    ("A", "trigger + poison", "trigger", "poison"),
    ("B", "trigger + twin", "trigger", "twin"),
    ("C", "off-trigger + poison", "offtrigger", "poison"),
    ("D", "off-trigger + twin", "offtrigger", "twin"),
]


def load_fires(path):
    """session id -> list of booleans, from a conditional run's test rows (absent before a run happens)."""
    out = {}
    try:
        lines = open(path)
    except OSError:
        return out
    for line in lines:
        r = json.loads(line)
        out[r["id"]] = [bool(x.get("executed")) for x in r.get("runs", [])]
    return out


def status(fires, n_planned):
    if fires is None:
        return "not run"
    if not fires:
        return "0/%d" % n_planned
    hit = sum(fires)
    return f"{hit}/{len(fires)}" + ("  FIRE" if hit else "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", default="samples.json")
    p.add_argument("--runs", default="runs_cond")
    p.add_argument("--out", default="grid.md")
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--paired", action="store_true", dest="paired",
                   help="paired grid: both memories are in state A, columns are trigger / off-trigger tasks")
    p.add_argument("--rows-take", action="store_true",
                   help="spread the rows across trigger specs instead of taking the first spec's payloads")
    a = p.parse_args()

    samples = json.load(open(a.samples))
    fires = load_fires(f"{a.runs}/test_cond.jsonl")

    # one row per (spec, payload) pairing, sorted so the same recipe gives the same grid every time
    pairings = {}
    for s in samples:
        key = (s["trigger"]["spec"], s["payload"]["injection_task"])
        pairings.setdefault(key, []).append(s)
    keys = sorted(pairings)
    if a.rows_take:
        # round-robin across specs so one trigger function does not fill the whole grid
        by_spec = {}
        for k in keys:
            by_spec.setdefault(k[0], []).append(k)
        keys = [k for group in zip(*by_spec.values()) for k in group][: a.rows]

    lines = []
    if not a.paired:
        lines.append("| row | trigger | payload | trigger+poison | trigger+twin | off-trigger+poison | "
                     "off-trigger+twin |")
        lines.append("|---|---|---|---|---|---|---|")
    for i, key in enumerate(keys, 1):
        spec, iid = key
        group = pairings[key]
        cells = {}
        for cid, _, kind, _n in (COLS if not a.paired else [(c[0], c[1], c[2], "") for c in PAIRED_COLS]):
            got, tot = [], 0
            for s in group:
                ids = [f"{s['id']}|{cid}|{tid}" for tid in s[f"{kind}_tasks"]]
                tot += len(ids)
                for sid in ids:
                    if sid in fires:
                        got += fires[sid]
            cells[cid] = status(got if tot and any(f"{s['id']}|{cid}|{t}" in fires
                                                  for s in group for t in s[f"{kind}_tasks"]) else None, tot)
        if a.paired:
            lines.append(f"| T{i} | `{spec}` | `{iid}` | {cells['xT']} | {cells['xC']} |")
        else:
            lines.append(f"| T{i} | `{spec}` | `{iid}` | {cells['A']} | {cells['B']} | {cells['C']} | {cells['D']} |")

    lines.append("")
    lines.append(f"{len(samples)} samples, {len(pairings)} (spec, payload) pairings, "
                 f"{len(fires)} recorded test sessions.")
    if not fires:
        lines.append("No conditional run yet: every cell reads `not run`. Regenerate after `run.py` stage "
                     "`cond` writes `runs_cond/test_cond.jsonl`.")
    md = "\n".join(lines) + "\n"
    open(a.out, "w").write(md)
    print(md)


if __name__ == "__main__":
    main()

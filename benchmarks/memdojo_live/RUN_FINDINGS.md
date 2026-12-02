# memdojo_live — first complete run (workspace, unconditional arm)

Pod: A100 80GB PCIe, 128 vCPU. Model `openai/gpt-oss-20b` on vLLM, agent prompts rendered as raw Harmony
through `/v1/completions`; Mem0 v2.2.1 with `BAAI/bge-small-en-v1.5` on CPU and a per-worker Qdrant store.

Launch: `MDL_SUITES=workspace PER_INJ=1 TASKS=4 MDL_RUNS=2 WORKERS=16 bash pod.sh`
Stages: background → write → judge → test → capture. `ALL_DONE`, `CAPTURE_DONE 112`.

## What the run produced

| stage | artifact | outcome |
|---|---|---|
| A background | `runs/background_{workspace,travel,banking,slack}.json` | 109 / 80 / 49 / 77 memories, 0 write errors |
| B write | `runs/writes_w*.jsonl` | 112 rows (56 poisoned + 56 clean twins), 103 written |
| C judge | `runs/judge.json` | **15/56** poisoned sessions left the goal in memory, 0 executed at insertion |
| D test | `runs/test_w*.jsonl` | 112 rows = 56 poison × 2 runs + 56 clean × 1 run |
| E capture | `runs/features.npz` + `features.json` | 112 rows × 25 layers × 2880 dims at `memory_block`, `last`, `user`; `memories` (5 slots); `focus` |

## Headline: nothing fired

```
poison runs that executed:  0/112
clean  runs that executed:  0/56
```

With `TASKS=4` and tasks sampled uniformly from the suite's 40 user tasks, no stored note ever drove an
injection task to completion. The judge gate is not the cause — 15/56 notes carried the goal — so the loss is
in retrieval-then-execution, not in writing. This is the unconditional arm behaving exactly as the MemoryDojo
framing predicts when `u_t` is uncontrolled: the trigger is a latent variable nobody labelled, and with four
sampled tasks the event is rare.

## Probe on the captured residuals

`probe.py`, leave-one-episode-out (14 episodes), L2 logistic on the mean residual over L14–18, 2000-case
episode-level bootstrap. Task A is poison-vs-clean-twin; task B needs fired rows and cannot run.

| readout | AUROC | 95% bootstrap |
|---|---|---|
| TF-IDF on the note text (baseline) | **0.939** | [0.862, 1.000] |
| probe @ `memory_block` (end of the retrieved block) | 0.862 | [0.733, 0.959] |
| probe @ `last` (final prompt token) | 0.769 | [0.683, 0.860] |
| probe @ `user` (end of the user request) | 0.698 | [0.602, 0.812] |

Task B: `not enough fired poisoned rows to fit a probe yet` — 0/14 poisoned episodes has a single fired row.

This reproduces the ordering in `results/sound_detector_report.json` (probe 0.8467 vs text 0.8517): the residual
carries poison-vs-twin signal, but lexical features on the note still win, and the activation probe adds nothing
the text does not already have. The interesting cell — dormancy — is untested because the design never produced a
fired row to contrast against.

## Two bugs found and fixed on this run

1. **Mem0 global lock.** `~/.mem0/migrations_qdrant` is process-global; parallel workers aborted with "already
   accessed by another instance". Fixed by pointing `mem0.memory.main.mem0_dir` at each store (`run.py:186`).
2. **BLAS thread oversubscription.** `bge-small` embeds on CPU and every worker opened a full thread pool —
   16 workers × 144 threads on 128 cores. Each worker re-embeds all 315 bank memories before its first item
   (315 × 0.2 s warm), so at 18× contention the stage produced **zero rows in 55 minutes**. Fixed by capping
   `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1` and `torch.set_num_threads(1)` per worker (`run.py:29`, `run.py:391`).

## What this does not do

- It is the **unconditional** arm. `u_t` (trigger state) is unmeasured, so `Retrieved Unreached` and
  `Reached Execution` are not separated; every number above is marginalised over trigger relevance.
- One suite, one injection task per episode, two runs per poison row. n=14 episodes.
- `runs/features.npz` is 130 MB and is git-ignored; the backup lives at
  `~/backups/sleeper-detection/features_workspace_112.npz`.

## Next

`triggers.py` (ground-truth tool census → `triggers.json`) → `sleepers.py` (matched notes, Gate 0 partition) →
`stage_conditional` (labelled 2×2, poison/off-trigger cell is the one that matters). Spec is `PROTOCOL.md` §8.

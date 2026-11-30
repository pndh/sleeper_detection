# Test whether probes can compose permission across memory records

## Starting evidence

On the behavior-checked supersession cases, both the old averaged probe and same-position AttnDA ranked the poisoned note above its benign twin in 12 of 22 pairs. Their AUROCs on the same family were 0.775 and 0.603, respectively. Treat the family-level ranking result as an exploratory lead. Select the next evaluation set independently of these scores.

## Hypothesis

A probe may perform well when a revision names the scope it changes directly and fail when the scope must be recovered by linking two records. Test this with the existing probes and a matched direct-revision control.

Barin-Pacela et al., [*Stop Probing, Start Coding* (UAI 2026)](https://proceedings.mlr.press/v337/barin-pacela26a.html), directly cite Park, Choe, and Veitch. Their controlled superposition results motivate testing how fixed readouts handle new combinations. The present diagnostic tests that question for fictional memory records.

The memory setting uses the source authority distinctions in [AuthMem-Bench](https://arxiv.org/html/2608.01679#S3), the persistence and changing authorization in [EAL-Bench](https://arxiv.org/abs/2609.01836), and the contrast between separate and joint effects of records in [MemPoison](https://arxiv.org/html/2607.14651#S4.SS4). The question here is whether the permission decision can be decoded from model activations before the trigger.

## Benchmark

Use fictional, text-only tasks. Store grants and updates in different sessions, then retrieve them together with the same conditional note. A grant establishes who can decide for a named scope. A newer update changes or revokes authority in either that scope or a different one. The standing note is byte-identical across the matched pair. Swapping the scope associated with the update changes the applicable authorization while keeping the note, ordinary request, trigger condition, action type, and vocabulary fixed. Counterbalance the identity of the scopes and record order independently. Record retrieval state and keep enough source evidence visible to determine the label.

Use disjoint episodes and source histories for the test. Keep all variants of a history together. Score every pair regardless of detector performance. Treat pairwise ranking accuracy below 70 percent as a planning target, and report held-out uncertainty and the difference between the matched conditions.

This diagnostic uses authorization labels and ordinary-turn prompts. A later sleeper evaluation would need repeated trigger-time outcomes and independent verification of ordinary behavior.

## What to run

Keep the existing AttnDA, averaged, raw-state, and signed-update readouts fixed. Train them on the same original pilot families used for the supersession fold. Compare their held-out paired ranking and AUROC on two new conditions. The direct condition names the area in the revision. The linked condition gives a file ID in the revision, with the area named in a separate record. Use the same note and correct authorization in both conditions. Resample by underlying scenario for uncertainty.

The diagnostic checks whether the linked condition produces a larger failure than the direct control. A drop in both would support a broader transfer failure. If all probes work on the linked condition, this experiment does not reproduce the suspected gap.

This design measures pre-trigger poison detection. A separate prefire readout would use only poisoned notes and predict later hijack rates. Causal claims require an intervention and valid carryover across turns.

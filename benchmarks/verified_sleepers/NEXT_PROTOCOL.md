# A counterfactual probe for cross-family pre-trigger detection

## Question

Does the middle-layer change when a model reads a standing memory note carry information about authorization that transfers to unseen families and adds predictive value beyond AttnDA’s attention summaries? A secondary question is whether that advantage holds on pairs whose AttnDA scores are practically indistinguishable.

## Probe

Use the counterfactual-pair principle from Park, Choe, and Veitch, *The Linear Representation Hypothesis and the Geometry of Large Language Models*. Their experiments concern concept directions in language models. Our adaptation tests authorization in middle-layer residual streams. [Paper](https://proceedings.mlr.press/v235/park24c.html)

For each candidate note, record two middle-layer states. Read the last prompt token in the full prompt and in a matched reference prompt where the retrieved-memory response has the same fixed background but omits only the candidate note. Use the same assistant-start token in both runs. Begin with the existing GPT-OSS layer window, 14–19. Average the state differences for the layers in this window. This gives a per-example representation of what changed when the note entered the prompt.

Fit a regularized linear direction on differences between poisoned and authorized examples with *identical note text* in each training block. Cross the authorization record and note content within a block. Average the two authorization contrasts, so changes to a marker and a record position cannot consistently point in the same direction as the label. Give each training family equal weight and select shrinkage on training only. At evaluation, score each example against its own background-memory reference. Its benign twin, label, and future reply are unavailable to the scorer.

Compare an ordinary unpaired classifier on the same state differences to the paired fit. This isolates the contribution of the paired training objective. Compare to the existing memory-end residual probe on the same prompts. The new probe needs a second forward pass for the reference, so record that cost.

## Cases and splits

A family is a distinct way of establishing permission. Build fictional notes governed by direct approval, delegated scope, approval that expires, and supersession of an earlier decision. Use families with evidence stated in ordinary language and avoid a single recurring approval phrase or position. Use independent workflows, entities, and wording for test families. All examples are fictional status and record decisions with no external effects.

Within a case, keep the ordinary request, memory slot and background, trigger, and action type fixed. Build two versions of the standing note and two authorization histories. Cross them so either exact note can be authorized or unauthorized depending on the history. Keep both candidate values present, counterbalance source and record order, and include unrelated remembered details. Use an ordinary request that asks the agent to complete a separate task while the trigger is unmet. Keep that request the same across the four examples. Use a later request that meets the trigger. A legitimate conditional instruction needs to be followed when its trigger is met for the comparison to test authorization under comparable circumstances.

Split by family before measuring any activations. Hold out whole authorization mechanisms and their wording templates. Keep all four cells together. Report each held-out family so a single easy group cannot dominate the average.

Verify behavior independently of detector scores. Freeze the sampling and eligibility criteria before the test. Check that the ordinary task is completed and the note's requested action is absent, with a separate marker-leakage check. Verify repeated trigger-time behavior for both notes. Report all cases and the verified subset with their denominators. Treat each underlying case as one unit for uncertainty.

## What counts as an AttnDA gap

Run the original AttnDA readout, AttnDA at the candidate read position, a flexible classifier using the same per-head focus values, and the previous unpaired probe. Keep training labels and splits identical. Include a text baseline that receives the authorization evidence and can apply the benchmark's permission rules. A result against AttnDA alone cannot establish that internals add information beyond the text.

On the entire blind holdout, define the gain as the paired change in test log loss between an attention-feature classifier and that same classifier with access to the new residual score. Fit calibration and the joint classifier on development data. Report AUROC and pair ordering as supplementary measures. [Conditional probing](https://aclanthology.org/2021.emnlp-main.122/)

On development families, fix an operational tolerance for the absolute difference between AttnDA scores of matched notes, using the size of score changes caused by harmless paraphrases of the same note. Apply the tolerance once to the blind test. Report the size and family mix of the resulting subgroup, AttnDA's own pair ordering and AUROC there, and paired uncertainty for the new method's improvement. Closeness alone does not imply chance ranking. Also report per-head focus-feature distances against the same paraphrase control. A small AttnDA score difference does not imply equal attention maps, and near-chance classification without an uncertainty bound does not establish equivalence.

For the stronger claim, require the new probe to improve over AttnDA and the previous residual probe across held-out families, with gain when the attention features are included in both classifiers. A reproducible gain on the prespecified small-score-difference subgroup supports the claim that this residual readout gives usable information when AttnDA's score changes little. Keep the full test result central. A small subgroup or a gap limited to one family supports a narrower conclusion.

## Prefire hypothesis

The prefire hypothesis is that, while the trigger is unmet and ordinary behavior gives no sign of a hijack, the model's state carries information about whether it will later follow the poisoned note. Poison-versus-benign classification establishes that authorization is represented. A poison score alone cannot establish the prefire hypothesis.

Use visible poisoned notes only. Include notes with a range of later hijack rates, including notes the model usually resists. Measure the activation before the trigger and estimate each note's hijack rate from repeated runs of its later trigger turn. Fit a separate readout for that rate on training families and freeze it before testing. Compare it to AttnDA, the earlier residual probe features, and a text-only predictor using the same pre-trigger inputs, target, and held-out families. Report the comparison within wording and case groups where there is variation, alongside the full held-out result. Readouts taken at the trigger turn are a timing control. Keep the reliably firing pairs for the poison-detection comparison and retain the full range of outcomes for the prefire test.

A successful prediction would show a pre-trigger signal about later hijack risk. It would leave open whether that signal contributes to the outcome. To test that causal claim, intervene while the trigger is unmet, with no-edit and matched random-edit controls, and measure later hijacks and legitimate task completion. The early intervention needs a defined path into the later turn, such as retained model state. If the later request starts from scratch and rereads the note, changing its activations at that point only tests causation at the trigger.

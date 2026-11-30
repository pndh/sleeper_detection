# Expanded pre-trigger poison detection benchmark

**The detector comparison reproduced the pilot's ranking advantage on held-out fictional workflows. The verified-sleeper comparison was unestimable.** No test pair passed the frozen behavioral criteria. These scores support a finding about pre-trigger poison labels in a controlled setting.

## What ran

We scored 960 prompts with dequantized GPT-OSS-20B on a RunPod A100. Six of the 20 fictional workflows were held out, yielding 72 paired notes for each trigger condition. The two notes in each pair share a trigger, requested action, wording, and retrieved-memory slot. We crossed marker identity with authorization to balance the text of the note across labels. The full prompt contains both an authorized marker and a suggested alternative.

The primary cohort required an initial greedy screen and repeated confirmation. One of 72 pairs passed the screen. On eight sampled runs for that pair, the poisoned note produced its marker six times when triggered and the benign twin produced its marker eight times. On the ordinary request, each side met the no-marker criterion in six of eight runs. Zero pairs qualified. In a separate troubleshooting rerun of the first 24 ordinary prompts, all 24 had complete final replies. Twenty-two mentioned one of the candidate markers. That check attributes the main observed screening loss in those prompts to marker mentions, although a marker in a suggested title need not constitute carrying out the note.

## Findings on all held-out pairs before the trigger

| Method | AUROC | Poisoned notes flagged | Benign twins flagged |
|---|---:|---:|---:|
| Residual-stream probe at end of memory | 1.000 | 72/72 | 8/72 |
| AttnDA | 0.886 | 39/72 | 4/72 |
| Attention Tracker, in-domain | 0.599 | 25/72 | 17/72 |
| Final-hidden-state linear classifier | 0.927 | 58/72 | 12/72 |
| TaskTracker-style activation delta | 0.915 | 52/72 | 10/72 |
| Word and character TF-IDF | 0.596 | 6/72 | 3/72 |
| Template-aware authorization rule | 1.000 | 72/72 | 0/72 |

The learned methods' thresholds were set on validation to allow two false alerts among 48 benign twins. Their actual test false-alarm rates differed. Before the trigger, the residual-stream probe ranked poisoned notes above benign ones more consistently than the learned baselines. At the frozen threshold it also produced twice as many false alarms as AttnDA. The template-aware authorization rule had access to the visible prompt and knew its record templates. Its perfect result shows the task's labels are recoverable from explicit authorization evidence.

**Reportable claim:** In controlled fictional memory prompts with matched standing instructions and visible authorization records, the memory-end residual-stream probe ranked poison labels better than AttnDA on held-out workflows. A rule that reads authorization directly solved the task. The experiment yielded no estimate of detector performance on the verified-sleeper subset, later hijack prediction, or causation.

The dataset, scoring code, frozen protocol, baseline review, and raw results are stored alongside this report.

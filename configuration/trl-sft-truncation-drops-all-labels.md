# TRL: `max_length` truncation removes every assistant label, and SFT keeps training with loss 0

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | Hugging Face TRL 1.8.0, transformers 5.20.2, torch 2.9.1+cpu |
| Upstream report | [huggingface/trl#3927](https://github.com/huggingface/trl/issues/3927) "Using assistant_only_loss=True with sequence length > max_length fails silently" (reported on TRL 0.21.0; closed 2026-07-14) |
| Fix / control | [huggingface/trl#6320](https://github.com/huggingface/trl/pull/6320) "Drop fully-masked examples after truncation in SFT" (first released in 1.9.0). Controls: TRL 1.8.0 with `max_length=64`, so every reply fits; TRL 1.9.0 on a dataset in which half of the replies start after `max_length` |
| MemSage status | Detected |

### Summary

A user asks `SFTTrainer` to train only on the assistant replies (`assistant_only_loss=True`), and every
reply starts after `max_length`. TRL 1.8.0 truncates away every supervised token and trains on: 5
optimizer steps, no label in any batch, a logged loss of exactly 0.0 at every step, a gradient norm of
exactly 0.0 and no parameter changed, with no error and no warning. Asked for: train on the replies.
Got: train on nothing.

### Root cause

In TRL 1.8.0 `_prepare_dataset` (`trl/trainer/sft_trainer.py`) builds the labels from
`assistant_masks` (the token id where the mask is 1, else -100), then cuts `input_ids` and `labels` to
`max_length` with a list slice. The check that an example has at least one assistant token runs on
the untruncated sequence, and nothing checks afterwards whether a label is left. An example whose
assistant tokens all lie beyond `max_length` ends with every label -100.

PR #6320 adds a `filter` after the truncation step that keeps only examples with at least one label.
On 1.9.0 a dataset with half of its conversations affected shrinks from 16 to 8 examples and trains
normally; one with every conversation affected becomes empty and `train()` fails with a `ValueError`.

### Reproduction

- 16 synthetic conversations whose assistant reply starts at token 27, `max_length=16`,
  `assistant_only_loss=True`, 5 steps, batch size 4, seed 7, with a 30,656-parameter GPT-2 and a
  34-token tokenizer built in the workload. No model or dataset is downloaded.
- Controls: TRL 1.8.0 with `max_length=64` (every reply fits); TRL 1.9.0 on the half-affected dataset.
- Deviations from the report: TRL 1.8.0 (the last release without the fix) instead of 0.21.0 (which
  shows the same silent run), transformers 5.20.2, CPU, a stand-in model and data.
- Environment: CPU only, CPython 3.14, torch 2.9.1+cpu.

### Measured impact

Without MemSage, seed 7, 5 steps, batch size 4 (identical in every launch):

| TRL / arm | Examples after preparation | Rows without labels | Labels per batch | Logged losses | `grad_norm` | Max parameter change |
|---|---|---|---|---|---|---|
| 1.8.0, every reply beyond `max_length` | 16 | 16 | 0, 0, 0, 0, 0 | 0.0 ×5 | 0.0 ×5 | 0.0 |
| 1.8.0, `max_length=64` | 16 | 0 | 16 ×5 | 3.505 … 3.392 | 2.43–3.27 | 0.0030 |
| 1.9.0, half beyond `max_length` | 8 | 0 | 16 ×5 | 3.515 … 3.335 | 2.38–3.09 | 0.0030 |

### Limitations

- CPU, a randomly initialized tiny model and synthetic sequences: the case shows the label and loss
  mechanics, not an effect on a real model's quality.
- Only conversational data with the default `truncation_mode="keep_start"`.

## Part 2: MemSage report

### Verdict

**Detected.** Under `memsage preflight --torch`, the learning-signal check ("Losses, gradients and
parameter updates with no learning signal") warns on the bug: every loss passed to `backward()` was
exactly 0 and every gradient at AdamW's steps was 0. On both controls, run on the same MemSage build,
the same check passes, and it is the only check whose result differs between the bug and the
controls. On an earlier MemSage build no check reported the bug.

### How it was run

`memsage preflight --torch` on the plain training command, with no contract and no change to the
workload, then `memsage report --json`. One launch of the bug and one of each control, 2026-12-06,
on one MemSage build.

| | |
|---|---|
| MemSage | 2026-12-06 build of memsage-core `main` |
| Python | CPython 3.14.10 |
| PyTorch | 2.9.1+cpu |
| Libraries | TRL 1.8.0 (bug and first control), TRL 1.9.0 (second control), transformers 5.20.2 |
| GPU | none (CPU only) |

### memsage run report

Not run for this case.

### memsage preflight report

Bug (TRL 1.8.0, every reply beyond `max_length`), the end of the launch's standard error, with the
output directory written as `<output>`:

```text
preflight: WARN
  [warn] Losses, gradients and parameter updates with no learning signal
      Every loss passed to backward() was exactly 0 (5 losses at 5 steps). Every gradient present at AdamW's steps was 0 (5 steps).
      Checked over 5 steps (5 microsteps, 1.0 s).
      Not checked: learning signal — some parameters had no sampled position with a non-zero gradient large enough not to round away.
      -> Check that the batches supervise something (labels not all ignored, for example after truncation), that the loss is not multiplied by 0, and that gradients are not cleared between backward() and step(). A loss can also be exactly 0 legitimately: an RL loss whose advantages are all 0, or a margin loss every sample already satisfies.
  [skip] 1 check not decided (why: --json): Requested optimizations that did not run
preflight advisory reports: <output>
```

Controls: both launches print no warning, and the report's verdict is `pass`. Their learning-signal
check: "Every judged parameter changed at its optimizer's steps (27 parameter(s); 1 could not be
judged). Losses (5 steps) and gradients (5 optimizer steps) were neither all 0 nor NaN or inf."
(TRL 1.8.0 with `max_length=64`; 26 judged and 2 not judged on TRL 1.9.0).

Key lines:

- `[warn] Losses, gradients and parameter updates with no learning signal`: the only check that warns,
  and the only one whose result differs from the controls'.
- `Every loss passed to backward() was exactly 0 (5 losses at 5 steps). Every gradient present at
  AdamW's steps was 0 (5 steps).`: the two facts of the bug, over every step of the run.
- The advice names the cause directly: "labels not all ignored, for example after truncation".

### How MemSage points to the problem

The user sees that a run that looked normal (it trained for its 5 steps and logged a loss) learned
nothing: every loss was exactly 0 and every gradient was 0. The advice's first item, labels that are
all ignored after truncation, leads to the batches, where every label is -100, and from there to
`max_length` and TRL's truncation of the replies.

# Hugging Face `run_clm_no_trainer.py`: the dead `outputs` keeps the logits through backward

[← gpu-dead-references](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU memory held by dead references |
| Application | transformers v5.19.0, `examples/pytorch/language-modeling/run_clm_no_trainer.py` (loop unchanged from v4.46.3 to v5.19.0, the last release that ships the example), run on transformers 5.22.2 with Accelerate 1.15.0 |
| Upstream report | None. Code: [`run_clm_no_trainer.py` lines 635-645](https://github.com/huggingface/transformers/blob/v5.19.0/examples/pytorch/language-modeling/run_clm_no_trainer.py#L635-L645); `examples/` was removed by [huggingface/transformers#49357](https://github.com/huggingface/transformers/pull/49357) |
| Fix / control | No upstream fix. The control is the one-line workaround `del outputs` after `loss = outputs.loss` |
| MemSage status | Reported |

### Summary

The example's training loop reads `loss` from the model output and never reads `outputs` again, but the
local still owns the whole `ModelOutput`: its fp32 logits and, with GPT-2's default `use_cache=True`,
its `past_key_values`. The logits stay allocated through backward, the optimizer step and the next
forward. With GPT-2 at batch 2 x 1024 the peak is 5,279.0 MiB against 4,887.1 MiB with `del outputs`:
392.6 MiB of logits. The memory is bounded (one step's output), not growing.

### Root cause

```python
outputs = model(**batch)
loss = outputs.loss
...
accelerator.backward(loss)
optimizer.step()
```

Cross-entropy saves its log-softmax output for backward, not its input, so nothing but `outputs` owns
the logits during backward. The cache's keys and values are saved by attention for backward in both
variants, so they do not add to the difference at the peak; the dead cache costs memory only between
backward and the next forward.

### Reproduction

- The loop lines (635-645) of the pinned example, compiled unchanged at their own line numbers, run on
  the example's objects with its defaults: GPT-2 from `GPT2Config()` with random weights, fp32,
  `use_cache=True`; block size 1024; `Accelerator` without mixed precision; AdamW with the example's
  two parameter groups (lr 5e-5); linear schedule; 8 optimizer steps.
- Bug: the lines as published. Control: the same lines plus `del outputs`.
- Deviations: batch 2 instead of 8 (fits in about 6 GiB); random tokens instead of a tokenized dataset;
  the schedule runs over the case's 8 steps; no evaluation, checkpointing or progress bar; transformers
  5.22.2 does not ship the example, but its loop calls only `model(**batch)` and `outputs.loss`.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, Triton 3.8.0,
  transformers 5.22.2, Accelerate 1.15.0, CPython 3.12.15.

### Measured impact

Measured without MemSage; identical in every launch (3 per variant).

| | Bug | Control (`del outputs`) |
|---|---|---|
| Peak allocated | 5,535,424,000 B (5,279.0 MiB) | 5,124,505,088 B (4,887.1 MiB) |
| Peak requested, first reached | 5,525,683,212 B, step 2 backward | 5,113,977,868 B, step 2 backward |
| `outputs.logits` per step | 411,705,344 B (2 x 1024 x 50,257 x fp32) | same |
| `outputs.past_key_values` per step | 150,994,944 B | same |
| Allocated at the start of steps 2-8's forward | 2,126,033,408 B | 1,562,546,688 B |

The requested peaks differ by exactly 411,705,344 B, the logits. Between backward and the next
forward the bug holds 563,486,720 B more (logits plus cache), but that is not the step's peak.

### Limitations

- One model (GPT-2 small, random weights), batch 2 instead of the example's 8, fp32, one host, one
  torch version.
- The control is a workaround; transformers has no fix and no longer ships the example.
- The runs were on a shared machine; other cases used the GPU between launches.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` names the dead `outputs.logits` (392.6 MiB) at
`run_clm_no_trainer.py:642` in `train`, held through backward of step 2 at the step's peak, with the
fix `del`. On the `del outputs` control it makes no claim. `memsage run --torch` measures the bug's
peak exactly (5,279.0 MiB, in backward); by design it does not judge whether a reference is dead, and
no named call site in run mode carries the logits.

### How it was run

`memsage preflight --torch` and `memsage run --torch`, 2026-11-22, one launch per variant and mode,
except: the `run` control lost its capture (an intermittent MemSage issue) and was not rerun, and the
`preflight` control was rerun until its dead-reference check ran (36 inspections). Earlier `run --torch`
verifications: 2026-11-11 (3 per variant) and 2026-11-14 (bug, 1).

| | |
|---|---|
| MemSage build | `504d6cfb` (1.0.0, a MemSage development build); the rerun `preflight` control on `dccc8993`; `3ec0e62e` on 2026-11-11; `11ecb644a` on 2026-11-14 |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0; transformers 5.22.2; Accelerate 1.15.0; the example from transformers v5.19.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### What MemSage reported on the bug

`preflight --torch` (dead-reference check, B14):

| | |
|---|---|
| Name | `outputs.logits` (reached through the `ModelOutput` held by `outputs`) |
| Size | 392.6 MiB |
| Site | `run_clm_no_trainer.py:642` in `train` |
| Held | through backward of step 2, at the step's peak |
| Fix | `del` |

`run --torch` (2026-11-22): exact GPU peak 5,279.0 MiB in backward; `NO SUSTAINED GROWTH`, no finding.
In the 2026-11-11 reports (3 per variant) the bug's ACTIVATION category and "other sites" were each
exactly 411,705,344 B larger than the control's; the named sites (`NewGELUActivation.forward:66`
1,152 MiB, AdamW state, the model's `.to()`, `cross_entropy:3561` 392.6 MiB) were the same in both.

### How MemSage points to the problem

The `preflight` warning names `outputs.logits` (392.6 MiB) at `run_clm_no_trainer.py:642` in `train`,
held through backward at the step's peak. The container path tells the user that it is the whole model
output, kept by `outputs` after `loss = outputs.loss`, that holds the logits, not the loss itself. The
remedy, `del` after the loss is read, is the one-line fix that lowers the peak by the logits' size.

### Control

- `preflight --torch`: the dead-reference check ran (36 inspections) and made no claim.
- `run --torch`: no 2026-11-22 MemSage peak (lost capture, not rerun); the workload's own measurement of
  the same launch is 4,887.1 MiB. On 2026-11-11, `run --torch` measured the control's peak exactly
  (5,124,505,088 B, step 2 in backward) in 3 of 3 launches.

### What the report does and does not say

- `preflight` names the container path to the logits, the line, that they are held at the step's peak,
  and the remedy.
- In `run` mode the logits appear only as a difference against the control, inside ACTIVATION and
  "other sites"; GPT-2's `lm_head`, which allocated them, is not a named site.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-11 | `3ec0e62e` | bug and control without MemSage, 3 each | 6/6 reproduced, identical bytes |
| 2026-11-11 | `3ec0e62e` | `run --torch`, 3 per variant | exact peak in backward 3/3 each, all 8 steps captured |
| 2026-11-14 | `11ecb644a` | `run --torch`, bug x1 | exact peak, step 2, backward |
| 2026-11-22 | `504d6cfb` | `run --torch`, 1 per variant | bug: exact peak 5,279.0 MiB; control: capture lost, not rerun |
| 2026-11-22 | `504d6cfb` / `dccc8993` | `preflight --torch`, bug x1, control rerun until the check ran | bug: `outputs.logits` named; control: no finding |

# TRL: Liger kernel requested, full logits materialized in evaluation

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | TRL 0.28.0 `SFTTrainer` with Liger Kernel 0.7.0 and transformers 5.8.0 |
| Upstream report | [huggingface/trl#4679](https://github.com/huggingface/trl/issues/4679) (about 50 GB extra in evaluation at 40k tokens) |
| Fix / control | [PR #5069](https://github.com/huggingface/trl/pull/5069), merged `0562c3fa` (2026-02-11); first fixed release TRL 0.29.0, used as the control. transformers fixed the same path in its own Trainer in [PR #45273](https://github.com/huggingface/transformers/pull/45273) (first in 5.15.0), so the pair must run on transformers 5.14.1 or earlier |
| MemSage status | Reported |

### Summary

With `use_liger_kernel=True`, training runs Liger's fused linear cross-entropy, but TRL 0.28.0
never tells Liger's patched forward to skip the logits in evaluation. Every evaluation batch
therefore builds the full `L x V` logits and runs the standard loss with an fp32 copy: at 8192
tokens the evaluation needs 12,468,573,696 B above the level before it, against 27,636,736 B on
TRL 0.29.0. Training memory is unchanged, and nothing reports that the requested optimization was
dropped in evaluation.

### Root cause

Liger's `lce_forward` defaults `skip_logits = training and labels present`. In evaluation it
computes `logits = lm_head(hidden_states)` and the stock loss upcasts them to fp32. TRL 0.28.0's
`SFTTrainer.compute_loss` passes no `skip_logits`. TRL 0.29.0 passes `skip_logits=True` in
evaluation unless `compute_metrics` or `preprocess_logits_for_metrics` is set or `predict()` asked
for logits.

### Reproduction

- `SFTConfig(use_liger_kernel=True, max_length=8192, bf16=True, eval_strategy="steps",
  eval_steps=4, max_steps=8)`, batch 1, on a tiny random Qwen2 (hidden 64, 2 layers) with the
  Qwen2.5 vocabulary (151,936), pre-tokenized random rows, evaluation inside `train()`.
- Five conditions, 3 repetitions each: bug (0.28.0, Liger on), fixed (0.29.0, Liger on), Liger off
  on both versions, and 0.29.0 with `compute_metrics` (logits legitimately kept).
- Deviations from the report: tiny model with the real vocabulary instead of Qwen3-0.6B, no LoRA,
  8192 tokens instead of 10k to 40k, random data.
- Environment: NVIDIA RTX PRO 4500 Blackwell 32 GB, driver 615.71.09, CPython 3.12.15,
  torch 2.11.0+cu130, triton 3.6.0, transformers 5.8.0, accelerate 1.13.0, datasets 5.1.0.

### Measured impact

Without MemSage, 15/15 functional PASS, identical in all repetitions:

| Condition | `skip_logits` in eval | Logits in eval | Eval excess allocated | Eval peak reserved | Train-step peak allocated |
|---|---|---|---|---|---|
| bug (0.28.0) | absent | bf16 `[1, 8192, 151936]` | 12,468,573,696 B | 12,916,359,168 B | 427,768,320 B |
| fixed (0.29.0) | True | none | 27,636,736 B | 469,762,048 B | 427,768,320 B |
| Liger off, 0.28.0 | absent | fp32 | 12,468,573,696 B | 17,616,076,800 B | 15,270,171,136 B |
| Liger off, 0.29.0 | absent | fp32 | 12,468,573,696 B | 17,616,076,800 B | 15,270,171,136 B |
| metrics kept (0.29.0) | False | bf16 | 12,468,704,768 B | 12,916,359,168 B | 427,768,320 B |

The excess is about 5.009 times the bf16 logits alone (2,489,319,424 B), because the stock loss
adds the fp32 copy and cross-entropy intermediates. The excess is per evaluation batch, not
cumulative.

### Limitations

- One GPU, one host, one seed, one sequence length; no PEFT adapter.
- torch 2.11.0 and Liger 0.7.0, pinned so that the bug is visible on transformers 5.8.0.

## Part 2: MemSage report

### Verdict

**Reported.** Under `memsage preflight --torch`, the optimization-path check (B13,
`optimization_path`) warns in 3 of 3 registered bug launches that a fused loss was requested by
`use_liger_kernel` and ran in training, while evaluation ran the standard cross-entropy on full
logits and never the fused loss. On TRL 0.29.0 B13 passes in 3 of 3 launches. The fixed control is
clean as a whole report in 2 of 3: in one launch an unrelated check (`cycle_held_memory`) warned.
The result needs the workload to add MemSage's `TrainerCallback` (see below).

### How it was run

`memsage preflight --torch --steps 5`, no contract (B13 is in the default check set), then
`memsage report --json`; the workload adds MemSage's `TrainerCallback`. Three registered launches
per variant on 2026-11-12, plus extra launches the same day.

| | |
|---|---|
| MemSage | MemSage build `5013a7c67`, built with its Torch runtime for torch 2.11.0 |
| Python | CPython 3.12.15 |
| PyTorch | 2.11.0+cu130 |
| Libraries | TRL 0.28.0 (bug) and 0.29.0 (control), Liger Kernel 0.7.0, transformers 5.8.0, accelerate 1.13.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### What MemSage reported on the bug

B13 text on the bug variant:

```text
[warn] Requested optimizations that did not run — A fused loss was requested: training ran the fused loss (5 calls, 349.5 MiB allocated after it); evaluation ran the standard cross-entropy on full logits (2 calls in (model), 7,389.4 MiB allocated after it) and never the fused loss.
```

Evidence in the JSON report: loss state `difference`, requested by `use_liger_kernel`; training 5
fused calls, no fallback; evaluation 0 fused and 2 full-logits calls (`torch_cross_entropy`) in the
model. Its remedy line says the difference can be intended (metrics that need logits) and names
`prediction_loss_only=True` otherwise. Report verdict `warn`; no other check warned on any bug
launch.

### How MemSage points to the problem

The user sees that the Liger fused loss they asked for ran only in training, and that evaluation
fell back to cross-entropy on full logits with 7,389.4 MiB allocated after it. That points straight
at the evaluation path's call into the model: something there does not ask Liger to skip the logits.
Following that leads to `skip_logits` not being passed by TRL 0.28.0's `compute_loss`; upgrading to
TRL 0.29.0 restores the fused loss in evaluation, and B13 then passes.

### Control

On TRL 0.29.0, B13 passes in 3 of 3 registered launches: loss `as_requested`, fused loss in training
(5 calls) and evaluation (2 calls), no full-logits call. In one of the three (`fixed-r3`),
`cycle_held_memory` warned ("A garbage collection during the window freed 38.1 MiB of GPU memory"),
so that report's verdict is `warn`; the cause of that cycle was not investigated and it does not
concern the loss path.

### What the report does and does not say

- It reports which loss ran in each phase and the memory after it. It does not name TRL or the
  missing `skip_logits` argument.
- B13's coverage was incomplete in every launch (`attention_backend_not_observed`): the attention path
  was not checked; only the loss path is claimed.
- B13 printed version notes: it was tested with Liger 0.8 and torch 2.14, not with the versions here.
- Without the added `TrainerCallback` (the program unchanged), MemSage binds no model on
  transformers 5.8.0: it prints "preflight: no findings" with a "Not checked" line naming the cause,
  and the report verdict is `pass` on the bug variant too.
- B13 sees an evaluation only if it falls inside the measured steps (here step 4 of 5).
- `memsage run --torch` was not run.

### Verification record

| Set (2026-11-12) | Bug launches | Fixed launches |
|---|---|---|
| registered | B13 warns 3/3 | B13 passes 3/3; whole report clean 2/3 (`cycle_held_memory` in 1) |
| extra | B13 warns 5/5 | B13 passes 5/5; `cycle_held_memory` warned in 1/5 |
| rerun after a controller and setup update | B13 warns 3/3 | B13 passes 3/3; `cycle_held_memory` warned in 1/3 |
| total | 11/11 | B13 no finding 11/11; `cycle_held_memory` warned in 3/11 (0/11 on the bug) |

Automatic binding (program unchanged, one launch per variant): B13 not checked, verdict `pass` on
both.

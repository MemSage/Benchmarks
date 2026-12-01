# transformers Trainer: Liger kernel requested, full logits materialized in evaluation

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | transformers 5.14.1 `Trainer` with Liger Kernel 0.8.1 |
| Upstream report | [huggingface/transformers#34822](https://github.com/huggingface/transformers/issues/34822) (closed by the stale bot 2024-12-28; no reproducer or root cause in the thread) |
| Fix / control | [transformers PR #45273](https://github.com/huggingface/transformers/pull/45273) (`0dad5454`, merged 2026-07-22), first in 5.15.0, used as the control. Same mechanism as [trl#4679](https://github.com/huggingface/trl/issues/4679) |
| MemSage status | Reported |

### Summary

With `use_liger_kernel=True` and no `compute_metrics`, the plain `Trainer` before 5.15.0 never tells
Liger's patched forward to skip the logits in evaluation. Training runs Liger's fused linear
cross-entropy, but every evaluation batch builds the full `L x V` logits and runs the standard loss
on them: at 8192 tokens peak allocated memory during evaluation is 12,468,573,696 B above the level
before it, against 27,603,968 B on 5.15.0. Evaluation thus costs what it costs without Liger, while
training stays at the Liger level. No error or warning is raised.

### Root cause

Liger's patched forward (`liger_kernel.transformers.model.qwen2.lce_forward`, Liger 0.8.1) sets
`skip_logits = self.training and (labels is not None or shift_labels is not None)` when the caller
passes none. `Trainer.evaluate()` sets `prediction_loss_only=True` when `compute_metrics` is None,
but before 5.15.0 `prediction_step` passes no `skip_logits`. PR #45273 adds `skip_logits=True` when
`use_liger_kernel` and `prediction_loss_only`.

```python
args = TrainingArguments(..., use_liger_kernel=True, eval_strategy="steps", bf16=True)
Trainer(model=model, args=args, train_dataset=train, eval_dataset=evaluation).train()   # no compute_metrics
```

### Reproduction

- A tiny random Qwen2 (hidden 64, 2 layers, vocabulary 151,936, fp32 parameters, bf16 autocast),
  random rows with labels = input_ids, 8192 tokens, batch 1, one seed, the plain `Trainer` with
  evaluation inside `train()`.
- Five conditions, 3 repetitions each: bug (5.14.1, Liger on), fixed (5.15.0, Liger on), Liger off
  on both versions, and 5.15.0 with `compute_metrics` set.
- What is tested: the explanation that the report is this mechanism. The reporter's model (Gemma2),
  versions (transformers 4.46.1, a 2024 Liger) and 60 GiB were not run.
- Environment: NVIDIA RTX PRO 4500 Blackwell (32 GB), CPython 3.12.15, torch 2.11.0+cu130,
  triton 3.6.0, tokenizers 0.22.2, accelerate 1.13.0, datasets 5.1.0.

### Measured impact

Without MemSage, 15/15 functional PASS, identical across the three repetitions:

| Condition | Eval `skip_logits` / logits | Eval excess allocated | Train-step peak |
|---|---|---|---|
| bug (5.14.1, Liger on) | absent / materialized | 12,468,573,696 B | 389,414,400 B |
| fixed (5.15.0, Liger on) | True / none | 27,603,968 B | 389,414,400 B |
| Liger off, 5.14.1 | absent / materialized | 12,468,573,696 B | 15,270,171,136 B |
| Liger off, 5.15.0 | absent / materialized | 12,468,573,696 B | 15,270,171,136 B |
| metrics kept (5.15.0) | absent / materialized | 12,468,704,768 B | 389,414,400 B |

The bug's excess is 5.009 times the bf16 logits (8192 x 151,936 x 2 B). It is per evaluation batch,
not cumulative.

### Limitations

- One model, one sequence length, one seed, batch 1, one GPU.
- Whether the reporter's Liger version used the same evaluation default was not checked; Gemma2 was
  not run.

## Part 2: MemSage report

### Verdict

**Reported.** Under `memsage preflight --torch`, the optimization-path check (B13,
`optimization_path`) warns in 3 of 3 bug launches that the fused loss requested by
`use_liger_kernel` ran in training while evaluation ran the standard cross-entropy on full logits.
On 5.15.0 B13 passes in 3 of 3 launches; in one of them an unrelated check (`cycle_held_memory`)
warned, so the whole report is clean in 2 of 3. The result needs the workload to add MemSage's
`TrainerCallback`.

### How it was run

`memsage preflight --torch`, no contract, with MemSage's `TrainerCallback` added by the workload,
then `memsage report --json`. Three launches per variant on 2026-11-13, plus one launch per variant
with the program unchanged (automatic binding).

| | |
|---|---|
| MemSage | MemSage build `a5e580af6`, built with its Torch runtime (torch 2.11 supported) |
| Python | CPython 3.12.15 |
| PyTorch | 2.11.0+cu130 |
| Libraries | transformers 5.14.1 (bug) and 5.15.0 (control), Liger Kernel 0.8.1, accelerate 1.13.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### What MemSage reported on the bug

B13, 3 of 3 bug launches, loss subject `difference`, `requested_by: ["use_liger_kernel"]`:

```text
A fused loss was requested: training ran the fused loss (5 calls, 349.5 MiB allocated after it); evaluation ran the standard cross-entropy on full logits (2 calls in (model), 7,389.4 MiB allocated after it) and never the fused loss.
```

Evidence: training 5 fused calls; evaluation 0 fused, 2 full-logits calls, path
`torch_cross_entropy`. No other check warned; report verdict `warn`.

### How MemSage points to the problem

The user sees that the Liger fused loss they enabled ran only in training, and that evaluation fell
back to cross-entropy on full logits, with 7,389.4 MiB allocated after it. That points at how the
Trainer's evaluation step calls the model: it does not ask Liger to skip the logits even though no
metrics need them. That leads to `prediction_step` not passing `skip_logits`; transformers 5.15.0
passes it, and B13 then passes.

### Control

On 5.15.0, B13 passes in 3 of 3 (loss `as_requested`): "The fused loss ran in training (5 calls)
and evaluation (2 calls)." In `fixed-r1`, `cycle_held_memory` warned ("A garbage collection during
the window freed 38.1 MiB of GPU memory on cuda:0 (rank 0)."), so that report's verdict is `warn`.
Whether that memory comes from a real reference cycle was not investigated; it does not concern the
loss path.

### What the report does and does not say

- It reports which loss ran in each phase and the memory after it. It does not name the Trainer's
  `prediction_step` or the missing `skip_logits`.
- B13's coverage was incomplete (`attention_backend_not_observed`): the attention path was not judged.
- B13 printed a version note: it was tested with torch 2.14, and this run uses 2.11.
- With the program unchanged, MemSage binds no model on transformers 5.14.1 or 5.15.0 (automatic
  binding is tested with 4.57.6 and 5.20.2): it prints "preflight: no findings" with a "Not checked"
  line naming the cause, and the report verdict is `pass`.

### Verification record

| Stage (2026-11-13) | Runs | Result |
|---|---|---|
| matrix, no MemSage | 15 | functional PASS 15/15, every memory rule met |
| bug under MemSage | 3 | B13 warns 3/3 |
| fixed under MemSage | 3 | B13 passes 3/3; whole report clean 2/3 (`cycle_held_memory` warned in 1) |
| automatic binding, bug and fixed | 1 + 1 | B13 not checked, report verdict `pass` |

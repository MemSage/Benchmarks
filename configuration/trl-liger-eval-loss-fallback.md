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
`optimization_path`, "Requested optimizations that did not run") warns in 3 of 3 registered bug
launches that a fused loss was requested by `use_liger_kernel` and ran in training, while evaluation
ran the standard cross-entropy on full logits and never the fused loss. The result needs the
workload to add MemSage's `TrainerCallback` (see below).

### How it was run

`memsage preflight --torch --steps 5`, no contract (B13 is in the default check set), then
`memsage report --json`; the workload adds MemSage's `TrainerCallback`. Three registered launches on
TRL 0.28.0 on 2026-11-12, plus extra launches the same day.

| | |
|---|---|
| MemSage | MemSage build `5013a7c67`, built with its Torch runtime for torch 2.11.0 |
| Python | CPython 3.12.15 |
| PyTorch | 2.11.0+cu130 |
| Libraries | TRL 0.28.0 (bug) and 0.29.0 (fixed), Liger Kernel 0.7.0, transformers 5.8.0, accelerate 1.13.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### memsage run report

Not run for this case.

### memsage preflight report

MemSage build `5013a7c67` (built with its Torch runtime, GPU capture working), 2026-11-12,
`memsage preflight --torch --steps 5` with the `TrainerCallback`, TRL 0.28.0, registered launch 1 of
3. This is the final report the launch printed (its standard error from the report header on; this
build still named the mode "training preflight" in the header). Launches 2 and 3 printed the same B13
warning with the same figures.

```text
memsage · training preflight · snapshot · process-1001-000000000000 · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      12,131.9 MiB      tracked peak 400.0 MiB at step 2 in forward; by category below, from B's peak, built
                                    from step 2; the peak is the highest bytes at an analysed point on this device;
                                    devices are never summed
    OPTIMIZER_STATE
                  149.0 MiB         37% of the tracked peak
    TEMPORARY     77.5 MiB          19% of the tracked peak
    PARAMETER     74.5 MiB          19% of the tracked peak
    ACTIVATION    53.6 MiB          13% of the tracked peak
    GRADIENT      37.1 MiB          9% of the tracked peak
    AUTOGRAD      8.1 MiB           2% of the tracked peak
    call site     149.0 MiB         AcceleratedOptimizer.step:179 <- Trainer._run_epoch:1763 <-
                                    Trainer._inner_training_loop:1509; OPTIMIZER_STATE; 37% of the tracked peak; from
                                    B's peak, built from step 2
    call site     74.5 MiB          PreTrainedModel.to:3650 <- Trainer._move_model_to_device:4415 <-
                                    Trainer.__init__:480; PARAMETER; 19% of the tracked peak
    call site     55.6 MiB          fused_linear_cross_entropy_forward:199 <-
                                    LigerFusedLinearCrossEntropyFunction.forward:324 <- li; TEMPORARY; 14% of the
                                    tracked peak
    call site     37.1 MiB          fused_linear_cross_entropy_forward:61 <-
                                    LigerFusedLinearCrossEntropyFunction.forward:324 <- lig; GRADIENT; 9% of the tracked
                                    peak
    call site     18.5 MiB          fused_linear_cross_entropy_forward:196 <-
                                    LigerFusedLinearCrossEntropyFunction.forward:324 <- li; TEMPORARY; 5% of the tracked
                                    peak
    other sites   65.2 MiB          16% of the tracked peak
  cuda:0 outside the step
                  12,131.9 MiB      tracked requested bytes, not in the step peaks; setup 74.5 MiB; restore 74.5 MiB at
                                    step 1; evaluation 12,131.9 MiB at step 5; setup's call sites not known (step 1's
                                    recorded peak, 315.4 MiB, is not setup's)

EVIDENCE  observed
  allocation site step 1 · accelerate/optimizer.py:179 in step
                  149.0 MiB (partial: partial from arming)
                                    81 blocks, most often 4 B (27 of them); allocated since the recording started before
                                    the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  7 more recorded entries with --verbose

COVERAGE
  allocation sites partial (trace_ring_full)
  allocator history stayed on until the capture ended, without further sites
  allocation sites measured for 3 steps; of the 3 kept in the record: 1 covered, 1 partial from arming, 1 not covered; 2
  shown, 0 of 16 MiB or more not shown (display limit 3), 1 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <output> --verbose
    machine-readable: memsage report <output> --json
    check whether growth continues in a long run (command template): memsage run --training <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <output>
preflight: WARN
  [warn] Requested optimizations that did not run
      A fused loss was requested: training ran the fused loss (5 calls, 349.5 MiB allocated after it); evaluation ran the standard cross-entropy on full logits (2 calls in (model), 7,389.4 MiB allocated after it) and never the fused loss.
      Checked over 4 steps (4 microsteps, 11.6 s).
      Not checked: requested optimizations — the requested attention implementation has no adapter, so which backend ran is unknown.
      -> This is a difference between the request and what ran, which can be intended: evaluation needs the logits when it computes metrics from them. If it is not, with the Hugging Face Trainer set prediction_loss_only=True, or compute the metric without the full logits.
      note: liger_kernel 0.7.0 was observed, but the check was tested with liger_kernel 0.8.
      note: torch 2.11.0+cu130 was observed, but the check was tested with torch 2.14.
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 4 steps (4 microsteps, 11.6 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (4 in all, 0.45 s per process); those steps ran with this memory freed
preflight advisory reports: <output>
capture: 1 + 0 processes, 1155.1 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `preflight: WARN` / `[warn] Requested optimizations that did not run`: B13, the only check that
  warns.
- `training ran the fused loss (5 calls, 349.5 MiB allocated after it); evaluation ran the standard
  cross-entropy on full logits (2 calls in (model), 7,389.4 MiB allocated after it) and never the
  fused loss.`: the requested optimization ran in one phase only.
- `cuda:0 outside the step ... evaluation 12,131.9 MiB at step 5`: the run's GPU peak is in
  evaluation (tracked training-step peak 400.0 MiB).
- `-> This is a difference between the request and what ran, which can be intended ... set
  prediction_loss_only=True`: the remedy, with the case where the difference is intended.

### How MemSage points to the problem

The user sees that the Liger fused loss they asked for ran only in training, and that evaluation
fell back to cross-entropy on full logits with 7,389.4 MiB allocated after it. That points straight
at the evaluation path's call into the model: something there does not ask Liger to skip the logits.
Following that leads to `skip_logits` not being passed by TRL 0.28.0's `compute_loss`; upgrading to
TRL 0.29.0 restores the fused loss in evaluation.

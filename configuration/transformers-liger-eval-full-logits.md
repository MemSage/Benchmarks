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
`optimization_path`, "Requested optimizations that did not run") warns in 3 of 3 bug launches that
the fused loss requested by `use_liger_kernel` ran in training while evaluation ran the standard
cross-entropy on full logits. The result needs the workload to add MemSage's `TrainerCallback`.

### How it was run

`memsage preflight --torch`, no contract, with MemSage's `TrainerCallback` added by the workload,
then `memsage report --json`. Three launches on transformers 5.14.1 on 2026-11-13, plus one launch
with the program unchanged (automatic binding).

| | |
|---|---|
| MemSage | MemSage build `a5e580af6`, built with its Torch runtime (torch 2.11 supported) |
| Python | CPython 3.12.15 |
| PyTorch | 2.11.0+cu130 |
| Libraries | transformers 5.14.1 (bug) and 5.15.0 (fixed), Liger Kernel 0.8.1, accelerate 1.13.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### memsage run report

Not run for this case.

### memsage preflight report

MemSage build `a5e580af6` (built with its Torch runtime, GPU capture working), 2026-11-13,
`memsage preflight --torch` with the `TrainerCallback`, transformers 5.14.1, launch 1 of 3. This is
the final report the launch printed (its standard error from the report header on). Launches 2 and 3
printed the same B13 warning with the same figures.

```text
memsage · torch preflight · snapshot · process-1001-000000000000 · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      12,131.9 MiB      tracked peak 364.0 MiB at step 2 in forward; by category below, from B's peak, built
                                    from step 2; the peak is the highest bytes at an analysed point on this device;
                                    devices are never summed
    OPTIMIZER_STATE
                  149.0 MiB         41% of the tracked peak
    PARAMETER     74.5 MiB          20% of the tracked peak
    ACTIVATION    53.6 MiB          15% of the tracked peak
    TEMPORARY     41.5 MiB          11% of the tracked peak
    GRADIENT      37.1 MiB          10% of the tracked peak
    AUTOGRAD      8.1 MiB           2% of the tracked peak
    call site     74.5 MiB          PreTrainedModel.to:3849 <- Trainer._move_model_to_device:4443 <-
                                    Trainer.__init__:485; PARAMETER; 20% of the tracked peak; from B's peak, built from
                                    step 2
    call site     74.5 MiB          Adam._init_group:178 (torch) <- AcceleratedOptimizer.step:179 <-
                                    Trainer._run_epoch:1773 <- Trai; OPTIMIZER_STATE; 20% of the tracked peak
    call site     74.5 MiB          Adam._init_group:182 (torch) <- AcceleratedOptimizer.step:179 <-
                                    Trainer._run_epoch:1773 <- Trai; OPTIMIZER_STATE; 20% of the tracked peak
    call site     37.1 MiB          fused_linear_cross_entropy_forward:68 <-
                                    LigerFusedLinearCrossEntropyFunction.forward:367 <- lig; GRADIENT; 10% of the
                                    tracked peak
    call site     20.9 MiB          fused_linear_cross_entropy_forward:105 <-
                                    LigerFusedLinearCrossEntropyFunction.forward:367 <- li; TEMPORARY; 6% of the tracked
                                    peak
    other sites   82.5 MiB          23% of the tracked peak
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
  11 more recorded entries with --verbose

COVERAGE
  allocation sites partial (trace_ring_full)
  allocator history stayed on until the capture ended, without further sites
  allocation sites measured for 4 steps; of the 4 kept in the record: 2 covered, 1 partial from arming, 1 not covered; 3
  shown, 0 of 16 MiB or more not shown (display limit 3), 1 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <output> --verbose
    machine-readable: memsage report <output> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <output>
preflight: WARN
  [warn] Requested optimizations that did not run
      A fused loss was requested: training ran the fused loss (5 calls, 349.5 MiB allocated after it); evaluation ran the standard cross-entropy on full logits (2 calls in (model), 7,389.4 MiB allocated after it) and never the fused loss.
      Checked over 4 steps (4 microsteps, 11.4 s).
      Not checked: requested optimizations — the requested attention implementation has no adapter, so which backend ran is unknown.
      -> This is a difference between the request and what ran, which can be intended: evaluation needs the logits when it computes metrics from them. If it is not, with the Hugging Face Trainer set prediction_loss_only=True, or compute the metric without the full logits.
      note: torch 2.11.0+cu130 was observed, but the check was tested with torch 2.14.
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 4 steps (4 microsteps, 11.4 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (4 in all, 0.44 s per process); those steps ran with this memory freed
preflight advisory reports: <output>
capture: 1 + 0 processes, 1210.4 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `preflight: WARN` / `[warn] Requested optimizations that did not run`: B13, the only check that
  warns.
- `training ran the fused loss (5 calls, 349.5 MiB allocated after it); evaluation ran the standard
  cross-entropy on full logits (2 calls in (model), 7,389.4 MiB allocated after it) and never the
  fused loss.`: the requested optimization ran in one phase only, with the memory cost of the other.
- `cuda:0 outside the step ... evaluation 12,131.9 MiB at step 5`: the GPU peak of the run is in
  evaluation, not in the training steps (tracked peak 364.0 MiB).
- `-> ... with the Hugging Face Trainer set prediction_loss_only=True, or compute the metric without
  the full logits.`: the remedy.

### How MemSage points to the problem

The user sees that the Liger fused loss they enabled ran only in training, and that evaluation fell
back to cross-entropy on full logits, with 7,389.4 MiB allocated after it. That points at how the
Trainer's evaluation step calls the model: it does not ask Liger to skip the logits even though no
metrics need them. That leads to `prediction_step` not passing `skip_logits`; transformers 5.15.0
passes it.

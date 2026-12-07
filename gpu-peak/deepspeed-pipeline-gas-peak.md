# DeepSpeed: pipeline parallelism with ZeRO-1 peaks higher at `gradient_accumulation_steps=2` than at 1

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | DeepSpeed 0.19.9 (built from its sdist, no native op), torch 2.14.1+cu130, Triton 3.8.0 |
| Upstream report | [deepspeedai/DeepSpeed#4602](https://github.com/deepspeedai/DeepSpeed/issues/4602) (2023) and [#5198](https://github.com/deepspeedai/DeepSpeed/issues/5198) (2024), both open |
| Fix / control | No fix found (2026-11-09). The control is `gradient_accumulation_steps=1` at the same micro-batch, the comparison both reports make |
| MemSage status | Attributed |

### Summary

Two reports say that with pipeline parallelism and ZeRO stage 1, `gradient_accumulation_steps=2`
(GAS) runs out of memory where GAS 1 does not, at the same micro-batch (#4602), and that a larger
accumulation keeps buffers allocated in backward until the end of the step (#5198). In the
reproduction the last pipeline stage peaks at 7,323.4 MiB at GAS 2 against 6,832.0 MiB at GAS 1,
491.4 MiB (1.07×) higher, identical to the byte in every launch. The first stage does not change.
Part of the difference, 210.0 MiB, is a second logits tensor that the last stage keeps; the other
281.4 MiB is not attributed, by the reports or by this case.

### Root cause

The identified part: in `_exec_backward_pass`, the last stage returns right after
`backward(self.loss)`, before the lines that free the output of `forward()` from the pipe buffer. Every
other stage frees it. The engine has two pipe buffers; at GAS 1 only one of them is filled, at GAS 2
both are, so the last stage keeps one fp16 logits tensor (196.5 MiB here) at GAS 1 and two at GAS 2,
through the step and between steps. In triage, clearing the last stage's kept outputs lowered the GAS 2 peak by
210.0 MiB, to 7,113.4 MiB.

The remaining 281.4 MiB (295,026,176 B) is not explained. It does not grow from GAS 2 to GAS 4.

### Reproduction

- Neither report has a script; #5198 gives its GPT-NeoX configuration. The case builds a
  GPT-NeoX-like `PipelineModule`: an embedding, 16 pre-LN blocks (hidden 1536, 16 heads, causal SDPA,
  a 4× MLP) and a LayerNorm with an untied 50,304-entry vocabulary head, `partition_method="parameters"`,
  2 stages, activation checkpointing of every block.
- Micro-batch 1 × 2048 tokens, fp16 with dynamic loss scaling, ZeRO stage 1 with #5198's settings
  (allgather and reduce buckets 5e8, `overlap_comm`, `reduce_scatter`, `contiguous_gradients`),
  gradient clipping 1.0, torch AdamW. 8 `train_batch` steps; the workload checks that no step was
  skipped for an fp16 overflow.
- Bug: GAS 2. Control: GAS 1, same micro-batch.
- Deviations: 2 stages as 2 processes on one GPU over gloo (NCCL refuses two ranks on one device), with
  the pipeline's send and recv staged through host memory; a scaled-down model (16 × 1536 instead of
  24 × 2048); torch AdamW instead of FusedAdam; torch 2.14.1 and DeepSpeed 0.19.9 instead of the
  2023-24 releases.
- Hardware/runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), CPython 3.12.15.

### Measured impact

Identical in every launch, with and without MemSage (12 launches):

| | bug (GAS 2) | control (GAS 1) |
|---|---|---|
| last stage: peak allocated | **7,679,101,952 B (7,323.4 MiB)** | **7,163,874,816 B (6,832.0 MiB)** |
| last stage: peak reserved | 11,484 MiB | 9,536 MiB |
| last stage: allocated at the start of steps 2-8 | 4,767,911,424 B (4,547.0 MiB) | 4,549,266,432 B (4,338.5 MiB) |
| last stage: pipe buffers after every step | 412,123,136 B (2 logits tensors) | 206,061,568 B (1) |
| first stage: peak allocated | 6,943,028,224 B (6,621.4 MiB) | 6,944,584,704 B (6,622.9 MiB) |

Of the 491.4 MiB, the second kept logits tensor accounts for 210.0 MiB of the peak and for most of
the 208.5 MiB of extra memory between steps.

### Limitations

- One scaled-down model, two emulated stages on one GPU over gloo, one torch and one DeepSpeed
  version. The reports' out-of-memory sizes depend on their larger models; this case shows the
  direction and a stable size, not an OOM.
- No fix exists. The control is the reports' own comparison, GAS 1, which also runs half the
  micro-batches per step.
- 281.4 MiB of the difference is not attributed. The 210.0 MiB of the kept logits comes from a triage
  measurement that is not part of the case's recorded runs.

## Part 2: MemSage report

### Verdict

**Attributed.** `memsage run --torch` on the last stage gives the exact peak, 7,323.4 MiB, and places
it in backward at GAS 2 and after backward at GAS 1. But it names no finding (`NO SUSTAINED
GROWTH`), and the difference is all in "other sites": its largest sites are ZeRO-1's own buffers in
both arms. `memsage preflight --torch`, on memsage-core `main`, binds the pipeline's model and warns
in both arms that logits-sized storages, allocated in the last stage's `forward` and held in a list,
stay allocated across the peak after their last use: 393.0 MiB (two 196.5 MiB tensors) on the bug,
196.5 MiB (one) on the control. Its warning describes the identified mechanism, which both arms share,
and its amounts differ by exactly the second kept tensor. Since the control warns too, the warning
alone does not tell the arms apart, and nothing in either report accounts for the other 281.4 MiB.

### How it was run

- `memsage run --torch` inside each of the two torchrun workers, rank 1 (the last stage) read with
  `memsage report --json`, 3 launches per arm, 2026-11-10, memsage-core `95c86a8d`.
- `memsage preflight --torch --output DIR --command -- torchrun --standalone --nproc-per-node=2
  workload.py --variant VARIANT`, one launch per arm, 2026-12-07, memsage-core `main` at
  `84571be35`, with its default 5-step window. That build includes memsage-core PR #1344 (merged as
  `937fb4307`), which binds the model of a DeepSpeed `PipelineEngine`; earlier builds did not
  (`custom_loop_no_model`, memsage-core#1333), so their reports said the model checks did not run.
  Under `preflight` the workload's peaks were 7,679,122,944 B (bug) and 7,163,895,808 B (control),
  20,992 B above the recorded ones, and both arms passed their checks.

| | |
|---|---|
| MemSage | memsage-core `95c86a8d` (`run`, 2026-11-10); `main` at `84571be35` (`preflight`, 2026-12-07) |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | DeepSpeed 0.19.9, Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, both stages on one GPU |

### memsage run report

Bug (GAS 2), rank 1, an excerpt of the rendered report (GPU UUID elided):

```text
NO SUSTAINED GROWTH
No sustained CUDA growth over steps 3-8
  GPU peak        7,323.4 MiB       highest allocated bytes observed during recorded step 3; includes the in-step
                                    maximum
  allocator peak  7,323.4 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   11,484.0 MiB      allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak     7,323.4 MiB       cuda:0 (GPU-…) allocated, whole run; reserved 11,484.0 MiB; lower bound
                                    (reset_race_possible)
  cuda:0 peak by phase
                  7,311.2 MiB       tracked requested bytes; step 2 in backward; steady 7,311.2 MiB in backward (steps
                                    2-3), 0 MiB; startup 6,863.6 MiB in optimizer; peak moved 1 times, last optimizer ->
                                    backward at step 2; usage layer unavailable (baseline not yet active)
    call site     2,318.7 MiB       DeepSpeedZeroOptimizer._optimizer_step:2983 <- DeepSpeedZeroOptimizer.step:3139 <-
                                    DeepSpeedEngi; 32% of the peak; from B's peak, built from step 2
    call site     1,159.4 MiB       DeepSpeedZeroOptimizer.__init__:560 <-
                                    DeepSpeedEngine._configure_zero_optimizer:2669 <- DeepSpe; 16% of the peak
    call site     579.7 MiB         DeepSpeedZeroOptimizer.flatten_dense_tensors_aligned:1399 <-
                                    DeepSpeedZeroOptimizer.__init__:505; 8% of the peak
    other sites   3,253.4 MiB       44% of the peak
```

Both arms, from `memsage report --json` of rank 1:

| | bug (GAS 2) | control (GAS 1) |
|---|---|---|
| GPU peak | 7,323.4 MiB, equal to the workload's, "during recorded step 3" | 6,832.0 MiB, equal, step 4 |
| peak by phase | step 2 in **backward**, steady 7,311.2 MiB | step 2 **after backward**, steady 6,823.3 MiB |
| largest call sites | `_optimizer_step:2983` 2,318.7 MiB, `__init__:560` 1,159.4 MiB, `flatten_dense_tensors_aligned:1399` 579.7 MiB; other sites 3,253.4 MiB | the same three; other sites 2,765.5 MiB |
| badge | `NO SUSTAINED GROWTH` | the same |

Key lines:

- `GPU peak 7,323.4 MiB`: the workload's exact peak. The control's is 6,832.0 MiB.
- `step 2 in backward`: the bug peaks in a backward, with the first micro-batch's logits still kept;
  the control peaks after its one backward. The last stage's peak is the same from step 2 on, so the
  `GPU peak` row (step 3 or 4) and the phase row (step 2) name different steps of the same value.
- `other sites 3,253.4 MiB` against 2,765.5 MiB: the 487.9 MiB difference between the arms is in the
  sites the report does not list. The three listed sites, ZeRO-1's optimizer state and flat
  partitions, are the same in both arms.

### memsage preflight report

Bug (GAS 2), the end of the launch's output, with the output directory written as `<output>` and the
GPU UUID elided:

```text
preflight: WARN
  Model bound automatically: PipelineModule and AdamW (custom loop; found through DeepSpeed ZeRO-1 in a pipeline engine, whose one parameter group's optimizer step is the training step).
  [warn] Ranks sharing one GPU
      GPU cuda:0 (GPU-…) is used by 2 ranks on one host: rank 1 holds 11.2 GiB, and rank 0 holds 8.6 GiB on it too (PyTorch reserved memory, the largest at a sample).
      Checked over 5 steps (12.8 s).
      -> Each rank should keep its memory on its own GPU: call torch.cuda.set_device(local_rank) before any CUDA work, and load models with device_map={"": local_rank} or without device_map.
  [warn] GPU memory held across a peak after its last use
      393.0 MiB of GPU memory stayed allocated across the peak of step 3 (7,311.2 MiB) after its last observed use:
  196.5 MiB, last used by aten::to outside forward, backward and the optimizer step of step 3; its release was requested outside forward, backward and the optimizer step of step 4; held by item 0 of a list; allocated at scenario.py:86 in forward (aten::mm) (6 times)
      Checked over 5 steps (12.8 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier.
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 5, per rank (ranks 0-1): libcublas.so.13 16.3 MiB; not growing.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (12.8 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (12.8 s).
      note: MemSage ran a garbage collection at every step boundary of the window (10 in all, 0.80 s per process); those steps ran with this memory freed
  [skip] 2 checks not decided (why: --json): Redundant copies under sharding; Losses, gradients and parameter updates with no learning signal
preflight advisory reports: <output>
```

Control (GAS 1), the same way:

```text
preflight: WARN
  Model bound automatically: PipelineModule and AdamW (custom loop; found through DeepSpeed ZeRO-1 in a pipeline engine, whose one parameter group's optimizer step is the training step).
  [warn] Ranks sharing one GPU
      GPU cuda:0 (GPU-…) is used by 2 ranks on one host: rank 1 holds 9.3 GiB, and rank 0 holds 8.6 GiB on it too (PyTorch reserved memory, the largest at a sample).
      Checked over 5 steps (10.3 s).
      -> Each rank should keep its memory on its own GPU: call torch.cuda.set_device(local_rank) before any CUDA work, and load models with device_map={"": local_rank} or without device_map.
  [warn] GPU memory held across a peak after its last use
      196.5 MiB of GPU memory stayed allocated across the peak of step 3 (6,823.4 MiB) after its last observed use:
  196.5 MiB, last used by aten::to outside forward, backward and the optimizer step of step 3; its release was requested outside forward, backward and the optimizer step of step 4; held by item 0 of a list; allocated at scenario.py:86 in forward (aten::mm) (3 times)
      Checked over 5 steps (10.3 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier.
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 5, per rank (ranks 0-1): libcublas.so.13 16.3 MiB; not growing.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (10.3 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (10.3 s).
      note: MemSage ran a garbage collection at every step boundary of the window (10 in all, 0.78 s per process); those steps ran with this memory freed
  [skip] 2 checks not decided (why: --json): Redundant copies under sharding; Losses, gradients and parameter updates with no learning signal
preflight advisory reports: <output>
```

Key lines:

- Bug: `393.0 MiB of GPU memory stayed allocated across the peak of step 3 (7,311.2 MiB)`, made of
  196.5 MiB storages `held by item 0 of a list; allocated at scenario.py:86 in forward`. 196.5 MiB is
  one of the last stage's fp16 logits (1 × 2048 × 50,304 × 2 B), and 393.0 MiB is two of them: the
  two pipe buffers that the last stage does not free. The 7,311.2 MiB is the requested bytes
  `preflight` tracks at that peak; the allocator's exact peak is 7,323.4 MiB.
- Control: the same warning with 196.5 MiB, one logits tensor, across step 3's peak (6,823.4 MiB
  requested; 6,832.0 MiB exact). The last
  stage keeps its forward output at GAS 1 too; there it is one tensor.
- `Ranks sharing one GPU` in both arms: the case runs its two pipeline stages as two processes on one
  GPU (see Reproduction), so this warning is about the case's setup, not the bug.

### How MemSage points to the problem

`memsage run` shows the size of the problem and where it is: 491.4 MiB more at GAS 2, in backward, on
the last stage only. Its listed sites are ZeRO-1's buffers, which do not change with GAS, so they do
not lead to the cause. `preflight` does: it names logits-sized tensors in a list, kept across the peak
after their last use, two at GAS 2 and one at GAS 1. A user who compares the two reports, or follows
the list to DeepSpeed's pipe buffers, finds the last stage's early return in `_exec_backward_pass`,
before outputs are freed. That explains 210 MiB of the peak difference; MemSage does not point to
the other 281.4 MiB.

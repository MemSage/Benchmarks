# PyTorch FSDP2 / DTensor: fused AdamW leaks one `DTensorSpec` reference per parameter per step

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | PyTorch 2.11.0+cu130 (FSDP2 `fully_shard`, DTensor, `AdamW(fused=True)`); the bug is in 2.10 and 2.11 |
| Upstream report | [pytorch/pytorch#181761](https://github.com/pytorch/pytorch/issues/181761) (FSDP2 training, about 80 `DTensorSpec` per step on 1 GPU), [pytorch/pytorch#188174](https://github.com/pytorch/pytorch/issues/188174) (+57.6 GB host RAM over about 102k steps in production); fixed. Introduced by [PR #161695](https://github.com/pytorch/pytorch/pull/161695) |
| Fix / control | [PR #181792](https://github.com/pytorch/pytorch/pull/181792), first released in 2.13.0. The control is torch 2.13.0+cu130 (not a single-commit pair) |
| MemSage status | Reported |

### Summary

On torch 2.10 and 2.11, every fused AdamW step on DTensor parameters leaks one native reference to a
`DTensorSpec` per parameter. The specs are never freed, not by `gc.collect()` and not after the model
and optimizer are deleted. In real FSDP2 training with 80 parameters, the live `DTensorSpec` count
grows by exactly 80 per step (2,006 -> 24,006 over steps 25-300) and host RSS by 52-61 kB per step;
2.13.0 stays flat. CUDA memory is flat in both: the leak is in host memory.

### Root cause

PR #161695 moved `OpSchema._recompute_comparison_key` into C++
(`torch/csrc/autograd/python_variable.cpp`). On the path without static kwargs it passes
`args_to_hash_tup.release().ptr()` to `PyTuple_Pack`. `PyTuple_Pack` takes its own references, so the
reference released from the RAII wrapper is never dropped, and every `DTensorSpec` in the schema's
`args_schema` leaks one reference.

The trigger: for each tensor argument of `aten::_fused_adamw_`, the DTensor dispatcher builds a new
`OpSchema` with a new `DTensorSpec` in `OpDispatcher._try_replicate_spec_for_scalar_tensor` (the step
count scalar), once per parameter per step. PR #181792 changes `release().ptr()` to `.ptr()`. 2.12.0
and later also avoid the trigger for these ops (PRs #174879 and #178301), so 2.13.0 calls
`_try_replicate_spec_for_scalar_tensor` 0 times.

### Reproduction

- `torchrun --standalone --nproc_per_node=1`, NCCL, world size 1. `nn.Sequential(40 x
  nn.Linear(256, 256))`, fp32, `fully_shard` per layer and on the root: 80 Shard(0) DTensor
  parameters. Real forward (`model(randn(4, 256)).sum()`), backward, `AdamW(lr=1e-4, fused=True)`,
  `zero_grad()`; 300 steps, counting live `DTensorSpec` objects every 25 steps after `gc.collect()`.
- Also: a minimal optimizer reproducer (8 DTensor parameters, assigned gradients, fused vs foreach
  AdamW) and the upstream regression test.
- For MemSage, the training loop was run for 6,000 steps (the 300-step run ends before a growth
  window can open).
- Deviations: one rank, no collectives; 300 steps instead of 100. The upstream loss is unbounded and
  becomes NaN at step 101 on both versions; the leak rate is the same before and after.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), CPython 3.12.15, torch 2.11.0+cu130
  (NCCL 2.28.9) and 2.13.0+cu130.

### Measured impact

Without MemSage (2026-10-24), 21-run matrix, all valid, identical across 3 repetitions:

| Arm | 2.11.0 (bug) | 2.13.0 (fixed) |
|---|---|---|
| FSDP2 training, live `DTensorSpec` (steps 25 / 50 / 300) | 2,006 / 4,006 / 24,006, +80.00 per step | 86, flat |
| FSDP2 training, left after teardown | 24,086 | 86 |
| FSDP2 training, host RSS slope (recorded) | +52 to 61 kB/step | +0.02 to 0.03 kB/step |
| Minimal reproducer, fused AdamW | 204 / 404 / 2,004 (steps 25 / 50 / 250), +8.00 per step | 12, flat |
| Minimal reproducer, foreach AdamW (2.11.0) | 12, flat | not run |
| Upstream regression test | fails: spec alive after `del`, refcount 2 | passes |

CUDA allocated memory is flat in every run.

### Limitations

- 2.11.0 against 2.13.0 measures the root fix and the trigger fixes together; the upstream test is
  the arm that isolates the root defect.
- One rank on one GPU; no multi-rank FSDP2.

## Part 2: MemSage report

### Verdict

**Reported.** Plain `memsage preflight` reported a `POTENTIAL LEAK` at
`distributed/tensor/_dispatch.py:694`, in `_try_replicate_spec_for_scalar_tensor`: 121.4 MiB in
2.04 M allocations, called from the training step. That is the upstream trigger site. `memsage run`
reported `POTENTIAL MEMORY LEAK DETECTED (3 suspects)`, two of them the growing site
`OpDispatcher._try_replicate_spec_for_scalar_tensor`. Neither names the holder, a leaked C++
reference.

### How it was run

One run of the bug per mode, on the 6,000-step FSDP2 training loop. The growth windows are in the
torchrun worker's (rank) report.

| | `run` | `preflight` (plain) |
|---|---|---|
| MemSage build | `f686ae99` (2026-11-25) | `09b2623d` (2026-11-27) |
| Python | CPython 3.12.15 | CPython 3.12.15 |
| PyTorch | 2.11.0+cu130 (NCCL 2.28.9) | 2.11.0+cu130 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

### What MemSage reported on the bug

- `preflight` (`09b2623d`): `POTENTIAL LEAK` at `distributed/tensor/_dispatch.py:694`
  (`_try_replicate_spec_for_scalar_tensor`), 121.4 MiB in 2.04 M allocations, called from the
  training step.
- `run` (`f686ae99`): `POTENTIAL MEMORY LEAK DETECTED (3 suspects)`, two of them the growing site
  `OpDispatcher._try_replicate_spec_for_scalar_tensor`.
- `preflight --torch` gives only an unrelated warning (fused AdamW ran foreach); the host leak is
  found by plain `preflight`.
- On 2026-11-14 (`run --torch`, build of that date): `POTENTIAL MEMORY LEAK DETECTED (3 suspects)`,
  `OpDispatcher._try_replicate_spec_for_scalar_tensor` (`_dispatch.py:694` and `:692`) and a tuple
  `<lambda>`, each in growth windows 3 and 5 of 5; the workload's live `DTensorSpec` count rose
  8,006 -> 480,006 and worker RSS by 330 MB.

### How MemSage points to the problem

The report shows host memory growing steadily during training, allocated in PyTorch's DTensor
dispatcher at `_try_replicate_spec_for_scalar_tensor`, millions of small allocations called from the
optimizer step. That function builds a new `OpSchema` and `DTensorSpec` for the step-count scalar of
each parameter, so the user learns that per-step DTensor metadata created for the fused optimizer is
never released. It narrows the search to the fused-AdamW dispatch path; switching to foreach AdamW or
upgrading to torch 2.13.0 (which contains PR #181792) avoids it. The leaked C++ reference itself is
not shown.

### Control

Not rerun on the 2026-11-25/27 builds. On 2026-11-14 (`run --torch`, build of that date, 6,000 steps)
torch 2.13.0 was `NO LEAK DETECTED`, no growing site in 2 growth windows (`DTensorSpec` 86 -> 86, RSS
+10 MB).

### What the report does and does not say

- It names the upstream site that creates the leaked objects and that it grows with every step.
- It does not name what holds them (a missing reference release in torch's C++ comparison key), or
  the object type `DTensorSpec`.
- The fixed comparison shows the trigger is not executed on 2.13.0, not that the objects are
  released.

### Verification record

| Date | Build | Run | Outcome |
|---|---|---|---|
| 2026-10-24 | none | 21-run matrix | 21/21 valid, reproduced |
| 2026-11-14 | build of that date | `run --torch`, bug x1, fixed x1, 6,000 steps | bug `POTENTIAL MEMORY LEAK DETECTED (3 suspects)`; fixed `NO LEAK DETECTED` |
| 2026-11-25 | `f686ae99` | `run`, bug x1 | `POTENTIAL MEMORY LEAK DETECTED (3 suspects)` |
| 2026-11-27 | `09b2623d` | plain `preflight`, bug x1 | `POTENTIAL LEAK` at `_dispatch.py:694`, 121.4 MiB |

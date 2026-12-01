# PEFT: LoRA-FA never updates the active adapter when a second adapter is loaded

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | Hugging Face PEFT at commit `f03916004` (version 0.21.3.dev0, in no release as of 2026-11-10); releases 0.21.0 and 0.20.0 observed |
| Upstream report | [huggingface/peft#4039](https://github.com/huggingface/peft/issues/4039) (open). The silent form comes from the guard added in [PR #3972](https://github.com/huggingface/peft/pull/3972) (merged 2026-10-19). [PR #4047](https://github.com/huggingface/peft/pull/4047) was closed unmerged on 2026-10-24 |
| Fix / control | No upstream fix. Control: the same commit and optimizer with a single adapter |
| MemSage status | Reported |

### Summary

With the LoRA-FA optimizer (`create_lorafa_optimizer`) and a second, never-activated adapter on the
same module, the active adapter's `lora_B` receives a non-zero gradient at every step but
`optimizer.step()` never changes it (delta exactly 0.0 after 5 steps, loss constant, 3 of 3 seeds).
No error is raised. With one adapter the same `lora_B` moves by 0.0498 to 0.0500 and the loss falls.

### Root cause

`LoraFAOptimizer.step` (`src/peft/optimizers/lorafa.py`) pairs LoRA parameters two at a time in
`named_parameters` order. With two adapters the order is `lora_A.default`, `lora_A.spare`,
`lora_B.default`, `lora_B.spare`, so the pairs are `(A.default, A.spare)` and
`(B.default, B.spare)` instead of one A/B pair per adapter.

- Releases up to 0.21.2: the first pair's "B" is `lora_A.spare`, whose gradient is `None`, and
  `step` raises `TypeError: unsupported operand type(s) for @: 'NoneType' and 'Tensor'`.
- From `f03916004` (PR #3972): a pair whose second member has no gradient is skipped, so the active
  adapter is silently never updated. This is the case's bug.

### Reproduction

- The reporter's CPU reproducer, unchanged in substance: one tiny module with LoRA, LoRA-FA
  optimizer, 5 optimizer steps, seeds 7, 11 and 23 (2 repeats each without MemSage).
- Bug arm: two adapters (`default` active, `spare` inactive) on PEFT `f03916004`. Control arm: one
  adapter on the same commit.
- Version observations: on the 0.21.0 and 0.20.0 wheels the two-adapter arm raises the `TypeError`
  at step 1 and the one-adapter arm updates.
- Environment: CPU only, CPython 3.14.4, torch 2.9.1+cpu, transformers 5.17.0, accelerate 1.15.0.

### Measured impact

Without MemSage and under MemSage (identical per-step numbers), per seed:

| Arm | Seed | grad norm, step 1 to 5 | `lora_B` max abs change | loss, step 1 to 5 |
|---|---|---|---|---|
| bug (two adapters) | 7 | 0.331177 to 0.331177 | 0.0 | 0.24405 to 0.24405 |
| bug | 11 | 0.515411 to 0.515411 | 0.0 | 0.332631 to 0.332631 |
| bug | 23 | 0.474432 to 0.474432 | 0.0 | 0.329038 to 0.329038 |
| control (one adapter) | 7 | 0.331177 to 0.264689 | 0.0498188 | 0.24405 to 0.220387 |
| control | 11 | 0.515411 to 0.46229 | 0.0499619 | 0.332631 to 0.295338 |
| control | 23 | 0.474432 to 0.444964 | 0.0499436 | 0.329038 to 0.307995 |

The inactive `lora_B.spare` is unchanged in the bug arm.

### Limitations

- The bug exists only on an unreleased commit, pinned as a source archive.
- No upstream fix: the control changes the configuration (one adapter), not the code.
- One tiny parameter (3x2), 5 steps, CPU only, one shared host.

## Part 2: MemSage report

### Verdict

**Reported.** Under `memsage preflight --torch` on MemSage build `e04d703d3`, the learning-signal
check (`learning_signal`, "Parameters the optimizer never changed") warns in 3 of 3 bug launches
that `LoraFAOptimizer` changed none of its parameters at 5 steps where they had a non-zero gradient
and learning rate, naming the active adapter's `lora_B`. On the earlier MemSage build `5013a7c67` no
check reported the bug.

### How it was run

`memsage preflight --torch --steps 5` with a training-intent contract (the active `lora_B` must
train and be in the bound optimizer `main`), then `memsage report --json`. One launch per seed
(7, 11, 23), 2026-11-13. CPU only; no GPU capture in this build.

| | |
|---|---|
| MemSage | MemSage build `e04d703d3` (2026-11-13); earlier MemSage build `5013a7c67` (2026-11-11/12) |
| Python | CPython 3.14.4 |
| PyTorch | 2.9.1+cpu |
| Libraries | PEFT `f03916004` (0.21.3.dev0), transformers 5.17.0, accelerate 1.15.0 |
| Hardware | CPU only |

### memsage run report

Not run for this case.

### memsage preflight report

MemSage build `e04d703d3`, 2026-11-13, `memsage preflight --torch --steps 5`, bug arm (two adapters
on the module, `default` active), seed 7. This is the final report the launch printed (its standard
error from the report header on). Seeds 11 and 23 printed the same checks and the same finding,
differing only in timings.

```text
memsage · torch preflight · snapshot · process-1001-000000000000 · overhead not measured
────────────────────────────────────────────────────────────────────────────
UNAVAILABLE  capture unavailable
No GPU training capture (capture_initialization_or_finalization_failed, training_runtime_probe_failed)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  No per-device GPU peak was recorded.

COVERAGE
  live storage cut unavailable: live_storage_missing
  step changes unavailable (unavailable: capture_initialization_or_finalization_failed, training_runtime_probe_failed)

NEXT
  → inspect the capture's detail
    memsage report <output> --verbose
    machine-readable: memsage report <output> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <output>
preflight: WARN
  [skip] Requested optimizations that did not run
      No optimization this check can observe was requested.
      Checked over 5 steps (5 microsteps, 0.1 s).
      Not checked: requested optimizations — the model's readable configuration requests no optimization this check can observe.
      note: torch 2.9.1+cpu was observed, but the check was tested with torch 2.14.
  [warn] Parameters the optimizer never changed
      LoraFAOptimizer changed none of its parameters at 5 steps where they had a non-zero gradient and learning rate: base_model.model.0.lora_B.default.weight (3×2, float32).
      Checked over 5 steps (5 microsteps, 0.1 s).
      -> Check that the optimizer updates every parameter it holds: a custom optimizer can skip parameters (for example by pairing them by position or name), or the optimizer may hold a different object than the model trains.
preflight advisory reports: <output>
capture: 1 + 0 processes, 2.0 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `preflight: WARN` / `[warn] Parameters the optimizer never changed`: `learning_signal`, the only
  check that warns.
- `LoraFAOptimizer changed none of its parameters at 5 steps where they had a non-zero gradient and
  learning rate: base_model.model.0.lora_B.default.weight (3×2, float32).`: the optimizer and the
  parameter it left unchanged, with the gradient and learning rate ruled out.
- `-> Check that the optimizer updates every parameter it holds: a custom optimizer can skip
  parameters (for example by pairing them by position or name)`: the remedy names the mechanism
  class of this bug.
- `UNAVAILABLE  capture unavailable`: no GPU capture on this CPU-only run; the check does not depend
  on it.

### How MemSage points to the problem

The user sees that the optimizer ran 5 steps with a non-zero gradient and learning rate, and still
left `lora_B.default` unchanged. That rules out a missing gradient or a frozen parameter and puts
the fault inside `LoraFAOptimizer.step`. Reading how `step` pairs `lora_A`/`lora_B` parameters, and
noticing the second adapter in `named_parameters`, leads to the mis-pairing. Until PEFT pairs the
parameters per adapter, the configuration with one adapter on the module trains.

# PEFT + mamba_ssm: LoRA on `in_proj`, `x_proj` and `out_proj` never gets a gradient

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | Hugging Face PEFT 0.10.0 on mamba_ssm 2.3.2.post1 (causal_conv1d 1.7.0), transformers 4.57.1 |
| Upstream report | [huggingface/peft#1612](https://github.com/huggingface/peft/issues/1612) (closed by the stale bot 2024-06-08; cause not established there) |
| Fix / control | No upstream fix. Control: mamba_ssm's slow path (`use_fast_path=False`) with `in_proj` not targeted |
| MemSage status | Reported |

### Summary

A user asks for LoRA on the projections of a Mamba language model, and the framework silently trains
only the embedding adapter. The 12 LoRA parameters on `in_proj`, `x_proj` and `out_proj` (2 layers)
have `grad None` at every step and never change, exactly the parameters the reporter listed, while
the 2 embedding LoRA parameters train and the loss falls (3 of 3 seeds). Their `requires_grad` is
True and they are in the optimizer; nothing fails on one GPU (with DDP on several GPUs the unused
parameters raise DDP's error, which the report quotes).

### Root cause

mamba_ssm's `Mamba.forward` does not call its projection modules. It multiplies by
`self.in_proj.weight` directly (`mamba_simple.py` line 136 in 2.3.2.post1) and, on the fast path,
passes `self.x_proj.weight` and `self.out_proj.weight` as tensors to the fused `mamba_inner_fn`
(lines 150, 152). PEFT replaces those modules with `lora.Linear` wrappers, but only a call of the
wrapper adds the `lora_B(lora_A(x))` term, so the adapters are never in the autograd graph. On the
slow path `x_proj` and `out_proj` are called as modules and their adapters train; `in_proj`'s stay
without a gradient.

### Reproduction

- `MambaLMHeadModel(MambaConfig(d_model=64, n_layer=2, vocab_size=128, ssm_cfg={"layer": "Mamba1",
  "use_fast_path": True}))`, randomly initialized, `get_peft_model` with
  `LoraConfig(target_modules=["x_proj", "embedding", "in_proj", "out_proj"], r=4, lora_alpha=8)`,
  5 AdamW steps (lr 1e-3) on random tokens, seeds 7, 11, 23, one GPU.
- Control: `use_fast_path=False` and `in_proj` left out of the targets (10 adapters).
- Deviations from the report: a stand-in model (no Cobra, vision encoder or pretrained
  Mamba-2.8B), no AMP or k-bit preparation, one GPU (no DDP); mamba_ssm 2.3.2.post1 and torch 2.9.1
  instead of the 2024 versions, whose `Mamba.forward` reads the three weights the same way (from
  reading the code). The module is named `embedding` in mamba_ssm (the report's `embeddings`
  matches no module).
- Environment: NVIDIA RTX PRO 4500 Blackwell (sm_120), CPython 3.12.15, torch 2.9.1+cu130.

### Measured impact

Without MemSage, 5 steps, the same on 2026-11-14 and 2026-11-24:

| Arm | Seeds | Adapters with `grad None` at every step | Adapters changed | Loss first to last |
|---|---|---|---|---|
| bug | 7, 11, 23 | 12 of 14 (in_proj 4, x_proj 4, out_proj 4) | 2 of 14 (embedding) | 4.875 to 4.732, 4.872 to 4.729, 4.856 to 4.711 |
| control | 7, 11, 23 | 0 of 10 | 10 of 10 | 4.875 to 4.726, 4.872 to 4.725, 4.856 to 4.706 |

### Limitations

- That the reporter's list has the same cause is an inference from the identical parameter list and
  the mamba_ssm code; their model code was not available.
- Only Mamba1 mixers; the Mamba2 mixer was not tested.

## Part 2: MemSage report

### Verdict

**Reported.** Under `memsage preflight --torch`, the update-eligibility
check (E9, "Trainable parameters that never got a gradient") warns in 3 of 3 bug launches and names
exactly the 12 bypassed adapters on `in_proj`, `x_proj` and `out_proj`, while the 2 embedding
adapters count as eligible. On an earlier MemSage build no check reported the bug.

### How it was run

`memsage preflight --torch --no-auto-bind --steps 5` with a training-intent contract naming every
LoRA parameter of the arm (14 on the bug arm) as expected to train and to be in optimizer `main`;
the workload binds the PEFT model and AdamW; then `memsage report --json`. One launch per seed
(7, 11, 23), 2026-11-24. The GPU training capture was not built in.

| | |
|---|---|
| MemSage | 2026-11-24; 2026-11-14; one-launch reruns on 2026-11-23 and 2026-12-04 |
| Python | CPython 3.12.15; 3.12.8 for the 2026-12-04 rerun |
| PyTorch | 2.9.1+cu130 |
| Libraries | PEFT 0.10.0, mamba_ssm 2.3.2.post1, causal_conv1d 1.7.0, transformers 4.57.1 |
| GPU | NVIDIA RTX PRO 4500 Blackwell |

### memsage run report

Not run for this case.

### memsage preflight report

2026-11-24, `memsage preflight --torch --no-auto-bind --steps 5`, bug arm,
seed 7. This is the final report the launch printed (its standard error from the report header on;
PyTorch's own warnings before it are left out). Seeds 11 and 23 printed the same checks, the same
12 names and the same counts, differing only in timings and process ids.

```text
memsage · torch preflight · snapshot · process-1005-000000000000 · overhead not measured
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
  [warn] Trainable parameters that never got a gradient
      Parameters expected to train were never eligible for an update.
        backbone.layers.0.mixer.in_proj.lora_A.default.weight
        backbone.layers.0.mixer.in_proj.lora_B.default.weight
        backbone.layers.0.mixer.out_proj.lora_A.default.weight
        backbone.layers.0.mixer.out_proj.lora_B.default.weight
        backbone.layers.0.mixer.x_proj.lora_A.default.weight
        backbone.layers.0.mixer.x_proj.lora_B.default.weight
        backbone.layers.1.mixer.in_proj.lora_A.default.weight
        backbone.layers.1.mixer.in_proj.lora_B.default.weight
        backbone.layers.1.mixer.out_proj.lora_A.default.weight
        backbone.layers.1.mixer.out_proj.lora_B.default.weight
        and 2 more (see --json)
      Checked over 5 steps (5 microsteps, 4.6 s).
      -> Find why each listed parameter has no gradient at its optimizer's steps, or declare it frozen, conditional or updated by another path.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (5 microsteps, 4.6 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.39 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Requested optimizations that did not run
preflight advisory reports: <output>
capture: 1 + 0 processes, 1258.5 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `preflight: WARN` / `[warn] Trainable parameters that never got a gradient`: E9, the only check
  that warns.
- `Parameters expected to train were never eligible for an update.` followed by the `lora_A` and
  `lora_B` of `in_proj`, `out_proj` and `x_proj` in layers 0 and 1; `and 2 more (see --json)`: in
  `--json` E9 has 12 findings `EXPECTED_PARAMETER_NEVER_ELIGIBLE`, none omitted, and counts
  `{"eligible": 2, "never_eligible": 12}` (the two embedding adapters are eligible).
- `Checked over 5 steps (5 microsteps, 4.6 s).`: every step of the window was judged.
- `UNAVAILABLE  capture unavailable`: the GPU capture was not built into this runtime; E9 does not
  depend on it.

### Rerun on 2026-12-04

One bug launch (seed 7) on a MemSage build of 2026-12-04, the same command; the control was not
rerun. The workload gave the same result (12 of 14 adapters with `grad None` at every step, loss
4.875 to 4.732). This build prints a shorter report. The launch's standard error, with the output directory written as `<output>`:

```text
preflight: WARN
  [warn] Trainable parameters that never got a gradient
      Parameters expected to train were never eligible for an update.
        backbone.layers.0.mixer.in_proj.lora_A.default.weight
        backbone.layers.0.mixer.in_proj.lora_B.default.weight
        backbone.layers.0.mixer.out_proj.lora_A.default.weight
        backbone.layers.0.mixer.out_proj.lora_B.default.weight
        backbone.layers.0.mixer.x_proj.lora_A.default.weight
        backbone.layers.0.mixer.x_proj.lora_B.default.weight
        backbone.layers.1.mixer.in_proj.lora_A.default.weight
        backbone.layers.1.mixer.in_proj.lora_B.default.weight
        backbone.layers.1.mixer.out_proj.lora_A.default.weight
        backbone.layers.1.mixer.out_proj.lora_B.default.weight
        and 2 more (see --json)
      Checked over 5 steps (5 microsteps, 16.1 s).
      -> Find why each listed parameter has no gradient at its optimizer's steps, or declare it frozen, conditional or updated by another path.
  [pass] Parameters the optimizer never changed
      Every judged parameter changed at its optimizer's steps (2 parameter(s); 12 more never had a gradient and were not judged).
      Checked over 5 steps (5 microsteps, 16.1 s).
      Not checked: parameter updates — some parameters the optimizer holds never had a gradient, so whether they should have changed was not judged.
      Not checked: parameter updates — some parameters had no sampled position with a non-zero gradient large enough not to round away.
      note: held by the optimizer, with no gradient at any step: base_model.model.backbone.layers.0.mixer.in_proj.lora_A.default.weight, base_model.model.backbone.layers.0.mixer.in_proj.lora_B.default.weight, base_model.model.backbone.layers.0.mixer.x_proj.lora_A.default.weight and 9 more.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (5 microsteps, 16.1 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.45 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Requested optimizations that did not run
preflight advisory reports: <output>
```

E9 warns on the same 12 adapters, with measured coverage. The 2026-11-24 bug launches also printed
PyTorch's warning "Deallocating Tensor that still has live PyObject references" during a backward
(only under MemSage: no launch without it printed the warning). The 2026-12-04 launch did not print it.

### How MemSage points to the problem

The user sees that exactly the LoRA adapters on `in_proj`, `x_proj` and `out_proj` never got a
gradient while the embedding adapter did, although all of them are trainable and in the optimizer.
That says the wrapped modules are not on the backward path, which leads to how `Mamba.forward` uses
them: it reads their `.weight` directly and passes it to the fused kernel instead of calling the
module, so PEFT's LoRA term never runs. On the slow path `x_proj` and `out_proj` are called as
modules and their adapters train; `in_proj` must be left out of the targets.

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

**Reported.** Under `memsage preflight --torch` on MemSage build `f6c62773`, the update-eligibility
check (E9) warns with coverage measured in 3 of 3 bug launches and names exactly the 12 bypassed
adapters (`EXPECTED_PARAMETER_NEVER_ELIGIBLE`), while counting the 2 embedding adapters as eligible.
On the control E9 passes with coverage measured and no finding in 3 of 3 launches, and no check
warns. On the earlier MemSage build `e04d703d3` no check reported the bug.

### How it was run

`memsage preflight --torch --no-auto-bind --steps 5` with a training-intent contract naming every
LoRA parameter of the arm (14 bug, 10 control) as expected to train and to be in optimizer `main`;
the workload binds the PEFT model and AdamW; then `memsage report --json`. One launch per seed and
arm, 2026-11-24. The GPU training capture was not built in.

| | |
|---|---|
| MemSage | 1.0.0, MemSage build `f6c62773` (2026-11-24); earlier MemSage build `e04d703d3` (2026-11-14); one-launch rerun on MemSage build `8b9fd7b1` (2026-11-23) |
| Python | CPython 3.12.15 |
| PyTorch | 2.9.1+cu130 |
| Libraries | PEFT 0.10.0, mamba_ssm 2.3.2.post1, causal_conv1d 1.7.0, transformers 4.57.1 |
| GPU | NVIDIA RTX PRO 4500 Blackwell |

### What MemSage reported on the bug

E9, 3 of 3 bug launches: warn, coverage measured, "Parameters expected to train were never eligible
for an update.", 12 findings `EXPECTED_PARAMETER_NEVER_ELIGIBLE` naming the `lora_A` and `lora_B` of
`in_proj`, `x_proj` and `out_proj` in layers 0 and 1, none omitted; counts
`{"eligible": 2, "never_eligible": 12}`; 5 of 5 steps qualifying. Report verdict `warn`. MemSage's
text output has `preflight: WARN` and "[warn] Trainable parameters that never got a gradient" with
10 of the 12 names and "and 2 more (see --json)".

### How MemSage points to the problem

The user sees that exactly the LoRA adapters on `in_proj`, `x_proj` and `out_proj` never got a
gradient while the embedding adapter did, although all of them are trainable and in the optimizer.
That says the wrapped modules are not on the backward path, which leads to how `Mamba.forward` uses
them: it reads their `.weight` directly and passes it to the fused kernel instead of calling the
module, so PEFT's LoRA term never runs. On the slow path `x_proj` and `out_proj` are called as
modules and their adapters train; `in_proj` must be left out of the targets.

### Control

E9 passes with coverage measured in 3 of 3 control launches: "Every expected parameter was eligible
for an update on all reported processes.", counts `{"eligible": 10}`, no finding. No check warns.
The report verdict is `inconclusive` because the GPU capture was not available in this build; the
checks above do not depend on it.

### What the report does and does not say

- It names the 12 parameters that never got a gradient. It does not name mamba_ssm's direct weight
  reads as the cause.
- `learning_signal` passed on bug and control alike: it judges only parameters with a non-zero
  gradient and counted the optimizer as having 2 members, not 14, without saying that 12 were never
  judged.
- E11 passed (every adapter is in the optimizer): membership is not this bug.
- On MemSage build `e04d703d3`, E9 skipped every step because of MemSage's own capture step hooks
  (`unknown_step:other_global_step_hooks`), so no check reported the bug. Which change between the
  two builds made E9 judge the steps was not bisected.
- All 3 bug launches on `f6c62773` printed PyTorch's warning "Deallocating Tensor that still has
  live PyObject references"; no other launch did. Its cause was not looked into.
- The contract declares the parameters; E9 without a contract was not tested.

### Verification record

| Date | MemSage build | Launches | Outcome |
|---|---|---|---|
| 2026-11-14 | `e04d703d3` | 3 bug, 3 control | bug reproduced 3/3; no check reported it; E9 skipped in all 6 |
| 2026-11-23 | `8b9fd7b1` | 1 bug, 1 control (seed 7) | same outcome as 2026-11-24; records not kept |
| 2026-11-24 | `f6c62773` | 3 bug, 3 control | E9 warns on exactly the 12 adapters 3/3; passes on the control 3/3 |

Under MemSage every launch gave the same per-module counts as its run without MemSage and the same
losses within 5e-7.

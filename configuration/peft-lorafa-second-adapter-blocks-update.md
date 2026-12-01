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
check (`learning_signal`) warns in 3 of 3 bug launches that `LoraFAOptimizer` changed none of its
parameters at 5 steps where they had a non-zero gradient and learning rate, naming the active
adapter's `lora_B`. It passes with coverage measured in 3 of 3 control launches. The control is
not clean by the case's registered rule: the optimizer-membership check (E11) is skipped for
`LoraFAOptimizer` in every launch, so the control reports end `inconclusive`.

### How it was run

`memsage preflight --torch --steps 5` with a training-intent contract (the active `lora_B` must
train and be in the bound optimizer `main`), then `memsage report --json`. One launch per seed and
arm (seeds 7, 11, 23), 2026-11-13. CPU only; no GPU capture in this build.

| | |
|---|---|
| MemSage | MemSage build `e04d703d3` (2026-11-13); earlier MemSage build `5013a7c67` (2026-11-11/12) |
| Python | CPython 3.14.4 |
| PyTorch | 2.9.1+cpu |
| Libraries | PEFT `f03916004` (0.21.3.dev0), transformers 5.17.0, accelerate 1.15.0 |
| Hardware | CPU only |

### What MemSage reported on the bug

`learning_signal`, 3 of 3 bug launches, coverage `measured` (also printed in MemSage's text output):

```text
LoraFAOptimizer changed none of its parameters at 5 steps where they had a non-zero gradient and learning rate: base_model.model.0.lora_B.default.weight (3×2, float32).
```

Report verdict `warn` in all three. `learning_signal` is the only check whose status or findings
differ between the bug and control arms.

### How MemSage points to the problem

The user sees that the optimizer ran 5 steps with a non-zero gradient and learning rate, and still
left `lora_B.default` unchanged. That rules out a missing gradient or a frozen parameter and puts
the fault inside `LoraFAOptimizer.step`. Reading how `step` pairs `lora_A`/`lora_B` parameters, and
noticing the second adapter in `named_parameters`, leads to the mis-pairing. Until PEFT pairs the
parameters per adapter, the configuration with one adapter on the module trains.

### Control

| Seed | `lora_B` change | `learning_signal` | E11 | E9 | Report verdict |
|---|---|---|---|---|---|
| 7 | 0.0498188 | pass, measured | skip, inconclusive | skip, inconclusive | inconclusive |
| 11 | 0.0499619 | pass, measured | skip, inconclusive | skip, inconclusive | inconclusive |
| 23 | 0.0499436 | pass, measured | skip, inconclusive | skip, inconclusive | inconclusive |

`learning_signal` on the control: "Every judged parameter changed at its optimizer's steps
(1 parameter(s))." No false positive. E11 ("optimizer 0: custom/sharded optimizer mapping
unsupported") and update eligibility (E9) do not support this optimizer, so the control is not a
clean pass by the case's rule.

### What the report does and does not say

- It names the parameter that did not change and the optimizer that did not change it. It does not
  explain why (the pairing by position).
- E11 and E9, the checks that look at the declared parameter, were skipped with inconclusive
  coverage in all 6 launches; they do not read `LoraFAOptimizer`.
- On the earlier MemSage build `5013a7c67` no check reported the bug: E9 and E11 were skipped in
  bug and control launches alike, and none of the 10 checks differed between the arms.

### Verification record

| Date | MemSage build | Launches | Outcome |
|---|---|---|---|
| 2026-11-11/12 | `5013a7c67` | 3 bug, 3 control | bug reproduced 3/3; no check reported it; control updated, no finding, nothing measured |
| 2026-11-13 | `e04d703d3` | 3 bug, 3 control | `learning_signal` warns 3/3 on the bug; passes 3/3 on the control; control reports `inconclusive` (E11 skipped) |

The first control run on 2026-11-13 was cut off by a host reboot after two launches and rerun in
full. In all monitored launches the per-step loss, gradient norm and delta equal the run without
MemSage.

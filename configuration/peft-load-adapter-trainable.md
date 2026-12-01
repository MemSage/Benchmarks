# PEFT: `load_adapter(is_trainable=True)` trains the wrong adapter

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | Hugging Face PEFT 0.20.0 and main before the fix (fix parent `15c0feda`, version 0.20.1.dev0) |
| Upstream report | [huggingface/peft#3580](https://github.com/huggingface/peft/issues/3580) (closed 2026-09-04); same root cause as [#3487](https://github.com/huggingface/peft/issues/3487) |
| Fix / control | [PR #3495](https://github.com/huggingface/peft/pull/3495), commit `fe85c550`; first fixed release 0.21.0. Controls: the fix commit and the 0.21.0 wheel |
| MemSage status | Reported |

### Summary

A frozen adapter (`default`) is loaded, then a second adapter (`other`) is loaded with
`is_trainable=True`. PEFT makes the *first* adapter trainable and leaves the requested one frozen.
An optimizer built over the `requires_grad` parameters at that point holds the wrong adapter.
Activating `other` afterwards makes it trainable and it receives gradients, but it is not in the
optimizer, so after 5 steps its change is exactly 0 and the loss stays constant. No error or
warning is raised.

### Root cause

`BaseTuner.inject_adapter` re-runs
`set_adapter(self.active_adapters, inference_mode=peft_config.inference_mode)` with the **new**
adapter's `inference_mode`, applied to the still-active `default` adapter. The fix snapshots and
restores the existing `requires_grad` states around adapter housekeeping, so
`load_adapter(..., is_trainable=True)` enables only the new adapter.

```python
model = PeftModel.from_pretrained(base, path, is_trainable=False)   # "default", frozen
model.load_adapter(path, adapter_name="other", is_trainable=True)    # buggy: default -> trainable, other -> frozen
```

### Reproduction

- A tiny `Linear(8, 8)` model with `LoraConfig(target_modules=["lin"], r=2)`, saved once and
  loaded twice as above. AdamW is built over the `requires_grad` parameters, then
  `set_adapter("other")`, then 5 MSE steps on synthetic data, seed 0, CPU. Every `requires_grad`
  state comes from PEFT; the script only observes.
- Bug variants: the fix's parent commit and the 0.20.0 wheel. Control variants: the fix commit and
  the 0.21.0 wheel.
- Deviation from the report: the issue's snippet has no training step; the optimizer and loop were
  added to expose the stated consequence. The bug is masked if `set_adapter("other")` is called
  before the optimizer is built.
- Environment: CPU only (Intel Core Ultra 9 285K), CPython 3.14.4, torch 2.9.1+cpu,
  transformers 5.17.0, accelerate 1.15.0.

### Measured impact

Without MemSage, 3 repeats per variant (bug 6/6, control 6/6, identical across repeats):

| Observation | Bug (fix parent, 0.20.0) | Control (fix commit, 0.21.0) |
|---|---|---|
| after load: `default` / `other` `requires_grad` | True / False | False / True |
| optimizer holds `default` / `other` | yes / no | no / yes |
| after `set_adapter("other")`: `other` trainable, gradient present | yes | yes |
| `other` max abs change after 5 steps | 0 | > 0 |
| `default` change | 0 | 0 |
| losses | finite, constant | finite, decreasing |

### Limitations

- A tiny synthetic model in a custom loop; the Hugging Face Trainer was not exercised.
- One host, CPU only, Python 3.14 only. Functional verification: no memory or overhead figures.

## Part 2: MemSage report

### Verdict

**Reported.** Under `memsage preflight --torch`, the optimizer-membership check (E11) warns on the
buggy PEFT that exactly the intended adapter's `lin.lora_A.other.weight` and
`lin.lora_B.other.weight` are trainable but in no optimizer group. On the fix commit and on 0.21.0
E11 passes with coverage measured.

### How it was run

`memsage preflight --torch` with a training-intent contract that requires exactly the two `other`
LoRA weights to be in one complete optimizer, then `memsage report --json`. The October runs used
the earlier command form (`preflight run --checks E11`). CPU only.

| | |
|---|---|
| MemSage | 1.19.3, MemSage build `e88efde6` (2026-10-25); MemSage build `16704b9f` (packaged runs, 2026-10-16) |
| Python | CPython 3.14.4 |
| PyTorch | 2.9.1+cpu |
| Libraries | PEFT fix parent `15c0feda` and 0.20.0 (bug), fix commit `fe85c550` and 0.21.0 (control); transformers 5.17.0, accelerate 1.15.0 |
| Hardware | CPU only, Intel Core Ultra 9 285K |

### What MemSage reported on the bug

E11 in the JSON report on the fix parent (rendered summary as recorded):

```text
E11_OPTIMIZER_MEMBERSHIP: WARN (coverage measured)
  missing: lin.lora_A.other.weight, lin.lora_B.other.weight
           (requires_grad=true, optimizer_group_count=0; report entry from sample 1:
            gradient_arrival_observed=false)
final raw sample (sample 4, microsteps 5): both missing parameters gradient_arrival_observed=true,
           last_gradient_microstep=5, gradient_arrival_missing_count=2
```

The same finding was reported on the 0.20.0 release.

### How MemSage points to the problem

The user sees that the two parameters of the adapter they loaded with `is_trainable=True` are
trainable and receive gradients, yet are in no optimizer group. Because these are exactly the
parameters the user asked to train, the report points at the step between loading the adapter and
building the optimizer; checking `requires_grad` right after `load_adapter` shows the requested
adapter frozen and `default` trainable. The fix is a PEFT version with PR #3495 (0.21.0); in the
buggy versions the problem is masked when `set_adapter` is called before the optimizer is built.

### Control

On the fix commit and on 0.21.0, E11 passes (outcome `covered`) with coverage measured, in every
launch.

### What the report does and does not say

- It names the two intended parameters, says they are trainable and in no optimizer group, and
  (in the final raw sample) that they received gradients. It does not say that the declared-frozen
  `default` adapter was made trainable instead, and it does not name `inject_adapter`.
- The report entry is rendered from MemSage's first sample, taken at bind before any backward, so
  the report itself shows `gradient_arrival_observed=false`; the later gradient arrival is only in
  the final raw sample.
- E8 (LoRA setup) could not assess this bug: its PEFT matcher supports only tested versions (0.21.0,
  0.18.1), and no buggy variant is one of them, so E8 skipped on the bug.
- E11 reports parameter metadata, not memory.

### Verification record

| Date | MemSage build | Launches | Outcome |
|---|---|---|---|
| 2026-10-15 | pre-packaging harness | fix parent x3, 0.20.0 x1; fix commit x3, 0.21.0 x1 | E11 warns `missing` (exactly the two `other` weights) on every bug launch; passes on every control launch |
| 2026-10-16 | `16704b9f`, fresh setup | 14 launches over the four variants | same outcomes |
| 2026-10-25 | `e88efde6`, `memsage preflight --torch` | one per variant (four) | E11 warns on the fix parent and 0.20.0; passes on the fix commit and 0.21.0 |
| 2026-11 (results index of 2026-11-22) | `bb435e6aa` | 1 bug, 1 control | same outcome; the CPU control passes only with a MemSage development change; not in the case's validation record |

A first E11 attempt on 2026-10-15 was stopped because the harness never closed the MemSage session;
it is kept as negative evidence and not counted. Workload observations under MemSage were identical
to those without it.

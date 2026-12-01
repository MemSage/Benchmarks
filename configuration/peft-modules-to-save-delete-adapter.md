# PEFT: `modules_to_save` copy stays frozen after `delete_adapter` falls back

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | Hugging Face PEFT 0.21.0 (affected: 0.20.0 through 0.21.2) |
| Upstream report | [huggingface/peft#3716](https://github.com/huggingface/peft/issues/3716) (closed 2026-09-17) |
| Fix / control | [PR #3743](https://github.com/huggingface/peft/pull/3743), commit `451a247e`; the control is the 0.21.0 wheel with only that commit's `src/peft/utils/other.py` hunk applied (no release contained the fix as of 2026-10-13) |
| MemSage status | Reported |

### Summary

Deleting the active adapter makes PEFT fall back to the remaining `default` adapter, but the
`default` adapter's `modules_to_save` copy is left inactive and frozen. The copy gets no gradient,
is left out of an optimizer built from the `requires_grad` parameters, is bypassed in forward
(0 calls) and never changes (weight delta 0). The LoRA weights of `default` still train and the
losses stay finite, so training continues with no error. With the fix the copy is active, trainable,
in the optimizer and changes.

### Root cause

`ModulesToSaveWrapper.delete_adapter` (`src/peft/utils/other.py`) returns early when the deleted
adapter never had a copy of the wrapped module. That skips the fallback `set_adapter(...)` that the
normal path performs, so the wrapper is left with no active adapter (`[]`). The `default` copy stays
at `requires_grad=False`, and forward uses the frozen original module. The fix runs the fallback
before the early return.

Trigger, from the fix's regression test:

```python
model = get_peft_model(MLP(), LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"]))
model.add_adapter("other", LoraConfig(target_modules=["lin0"]))
model.set_adapter("other")      # lin1's wrapper has no "other" copy: active list becomes []
model.delete_adapter("other")   # falls back to "default", but lin1's copy is not re-activated
```

### Reproduction

- A tiny MLP with synthetic data on CPU, seed 0, the trigger above, then 5 AdamW steps over the
  `requires_grad` parameters (the way the Hugging Face Trainer builds its optimizer).
- Bug: PyPI PEFT 0.21.0 (its `other.py` is byte-identical to the fix's parent commit).
  Control: the same wheel with the fix hunk applied (byte-identical to `other.py` at the fix commit).
  The fix's parent and fix commits were also run directly in the pre-packaging stage, with the same
  results.
- Deviation from the report: the trigger is the LoRA form from the fix's regression test; the
  issue's ShadowConfig example was not reproduced.
- Environment: CPU only (Intel Core Ultra 9 285K), Ubuntu with glibc 2.43, CPython 3.14.4,
  torch 2.9.1+cpu, transformers 5.17.0, accelerate 1.15.0.

### Measured impact

Without MemSage, identical in every repeat (6/6 bug, 6/6 control in the pre-packaging stage):

| Observation on the `lin1` copy of `default` | Bug (0.21.0) | Control (fix applied) |
|---|---|---|
| `default` active on the `lin1` wrapper | no (active list `[]`) | yes |
| `requires_grad` | False | True |
| gradient | none | present |
| in the optimizer | no | yes |
| forward calls | 0 | > 0 |
| weight change after 5 steps | 0 | > 0 |
| `default` LoRA weights trained, losses finite | yes | yes |

### Limitations

- A tiny synthetic MLP in a custom training loop; the Hugging Face Trainer was not exercised.
- The optimizer is built from the `requires_grad` parameters. With an optimizer over all
  parameters the copy would be a member but still receive no gradient; that variant was not run.
- One host, CPU only, Python 3.14 only. Functional verification: no memory or overhead figures.

## Part 2: MemSage report

### Verdict

**Reported.** Under `memsage preflight --torch`, two checks warn on the buggy PEFT in the same
report. The LoRA setup check (E8) reports that `lin1`'s `modules_to_save` copy for adapter
`default` is inactive and that its weight and bias are frozen although they should train. The
optimizer-membership check (E11) reports exactly those two parameters as missing from every
optimizer.

### How it was run

`memsage preflight --torch` with a training-intent contract (the `default` adapter's LoRA targets
and the exact parameter set expected to train: the LoRA A/B weights and the `lin1` copy's weight and
bias), then `memsage report` and `memsage report --json`. CPU only; GPU capture was not part of
this build.

| | |
|---|---|
| MemSage | 1.19.3, MemSage build `e88efde6` (2026-10-25); earlier MemSage build `16704b9f` (2026-10-14) |
| Python | CPython 3.14.4 |
| PyTorch | 2.9.1+cpu |
| Libraries | PEFT 0.21.0 (bug) and 0.21.0 + fix hunk (fixed), transformers 5.17.0, accelerate 1.15.0 |
| Hardware | CPU only, Intel Core Ultra 9 285K |

### memsage run report

Not run for this case.

### memsage preflight report

MemSage build `e88efde6`, 2026-10-25, `memsage preflight --training` (the earlier name of
`--torch`), one launch on PEFT 0.21.0 (bug). The text report (`memsage preflight report DIR`, exit 1)
as recorded in the case README; the GPU capture summary that followed it (`UNAVAILABLE capture
unavailable`, `training_capture_manifest_missing`) was not kept.

```text
preflight: WARN
  [warn] LoRA setup and trainability
      LoRA target findings were observed; base weights not quantized (plain fp32, 1.0 KiB).
        lin1 (adapter default): expected active modules_to_save copy, found disabled or inactive. Check the active adapter for the saved/trainable head.
        parameter lin1.modules_to_save.default.weight (adapter default): expected requires_grad=True in this phase, found requires_grad=False. Check adapter loading and the phase's freeze/unfreeze policy.
        parameter lin1.modules_to_save.default.bias (adapter default): expected requires_grad=True in this phase, found requires_grad=False. Check adapter loading and the phase's freeze/unfreeze policy.
      Checked over 5 steps (5 microsteps, 0.0 s).
  [warn] Trainable parameters missing from the optimizer
      2 parameters that should train were in no optimizer at any of the 8 checks MemSage made, from when the model and optimizer were bound (phase train) to the end of the run. An optimizer's step() only updates the parameters it holds.
        lin1.modules_to_save.default.bias   [2]  float32
        lin1.modules_to_save.default.weight   [2, 20]  float32
      No gradient was seen for them.
      They had requires_grad=False at the last check. While frozen, backward gives them no gradient, and an optimizer built from the trainable parameters leaves them out.
      MemSage looked at optimizer membership at those checks only; it did not compare weight values.
      Checked over 5 steps (5 microsteps, 0.0 s).
      -> These parameters are frozen (requires_grad=False) although they should train. Find what froze them (for PEFT: check which adapter is active, for example after delete_adapter or set_adapter), unfreeze them, then make sure the optimizer holds them.
```

The same launch's `memsage report --json`: the status of every check, then E8 and E11 with their
findings (process and scope bookkeeping left out).

```json
{
  "verdict": "warn",
  "checks": [
    {"id": "sequence_truncation", "status": "skip", "coverage_state": "inconclusive", "message": "Truncation was not checked: no comparable observations."},
    {"id": "lora_targets", "status": "warn", "coverage_state": "measured", "message": "LoRA target findings were observed; base weights not quantized (plain fp32, 1.0 KiB)."},
    {"id": "E11_OPTIMIZER_MEMBERSHIP", "status": "warn", "coverage_state": "measured", "message": "Optimizer membership gaps were observed on 2 retained parameter/rank entries."},
    {"id": "E9_UPDATE_ELIGIBILITY", "status": "skip", "coverage_state": "inconclusive", "message": "Update eligibility was not checked."},
    {"id": "sharding_redundancy", "status": "skip", "coverage_state": "not_checked", "message": "No sharding claim: the run is not sharded."},
    {"id": "phase_memory", "status": "pass", "coverage_state": "partial", "message": "Phase memory was measured; no comparable regression was established."},
    {"id": "cuda_oom", "status": "skip", "coverage_state": "inconclusive", "message": "B8 could not confirm its window: closed_before_exit Note: Torch 2.9.1+cpu is not among B8's tested versions (2.14.1+cu130)."}
  ],
  "lora_targets": {
    "status": "warn",
    "coverage_state": "measured",
    "message": "LoRA target findings were observed; base weights not quantized (plain fp32, 1.0 KiB).",
    "remedy": null,
    "evidence": {
      "outcome": "findings",
      "findings": [
        {
          "actual": "disabled or inactive",
          "adapter": "default",
          "code": "LORA_EXTRA_MODULE_INACTIVE",
          "expected": "active modules_to_save copy",
          "first_sample": 1,
          "last_sample": 8,
          "name": "lin1",
          "phase": "train",
          "rank": 0,
          "remedy": "Check the active adapter for the saved/trainable head."
        },
        {
          "actual": "requires_grad=False",
          "adapter": "default",
          "code": "LORA_PARAMETER_FROZEN",
          "expected": "requires_grad=True in this phase",
          "first_sample": 1,
          "last_sample": 8,
          "name": "lin1.modules_to_save.default.weight",
          "phase": "train",
          "rank": 0,
          "remedy": "Check adapter loading and the phase's freeze/unfreeze policy."
        },
        {
          "actual": "requires_grad=False",
          "adapter": "default",
          "code": "LORA_PARAMETER_FROZEN",
          "expected": "requires_grad=True in this phase",
          "first_sample": 1,
          "last_sample": 8,
          "name": "lin1.modules_to_save.default.bias",
          "phase": "train",
          "rank": 0,
          "remedy": "Check adapter loading and the phase's freeze/unfreeze policy."
        }
      ]
    }
  },
  "E11_OPTIMIZER_MEMBERSHIP": {
    "status": "warn",
    "coverage_state": "measured",
    "message": "Optimizer membership gaps were observed on 2 retained parameter/rank entries.",
    "remedy": "These parameters are frozen (requires_grad=False) although they should train. Find what froze them (for PEFT: check which adapter is active, for example after delete_adapter or set_adapter), unfreeze them, then make sure the optimizer holds them.",
    "evidence": {
      "outcome": "missing",
      "missing": [
        {
          "adapters": [],
          "alias_count": 1,
          "aliases": ["lin1.modules_to_save.default.bias"],
          "dtype": "torch.float32",
          "equivalent_update_declared": false,
          "gradient_arrival_observed": false,
          "last_gradient_microstep": null,
          "latest_gradient_arrival_observed": false,
          "latest_gradient_microstep": null,
          "logical_bytes": 8,
          "microsteps": 0,
          "module": "lin1.modules_to_save.default",
          "name": "lin1.modules_to_save.default.bias",
          "numel": 2,
          "optimizer_group_count": 0,
          "optimizer_groups": [],
          "phase": "train",
          "rank": 0,
          "requires_grad": false,
          "role": "base",
          "sample_index": 1,
          "shape": [2]
        },
        {
          "adapters": [],
          "alias_count": 1,
          "aliases": ["lin1.modules_to_save.default.weight"],
          "dtype": "torch.float32",
          "equivalent_update_declared": false,
          "gradient_arrival_observed": false,
          "last_gradient_microstep": null,
          "latest_gradient_arrival_observed": false,
          "latest_gradient_microstep": null,
          "logical_bytes": 160,
          "microsteps": 0,
          "module": "lin1.modules_to_save.default",
          "name": "lin1.modules_to_save.default.weight",
          "numel": 40,
          "optimizer_group_count": 0,
          "optimizer_groups": [],
          "phase": "train",
          "rank": 0,
          "requires_grad": false,
          "role": "base",
          "sample_index": 1,
          "shape": [2, 20]
        }
      ]
    }
  }
}
```

Key lines:

- `[warn] LoRA setup and trainability`: `lin1 (adapter default): expected active modules_to_save
  copy, found disabled or inactive` (`LORA_EXTRA_MODULE_INACTIVE`) and the copy's weight and bias
  `found requires_grad=False` (`LORA_PARAMETER_FROZEN`).
- `[warn] Trainable parameters missing from the optimizer`: exactly
  `lin1.modules_to_save.default.bias` and `.weight`, in no optimizer at any of the 8 checks
  (E11 outcome `missing`, coverage `measured`).
- `-> ... check which adapter is active, for example after delete_adapter or set_adapter`: the
  remedy names the call that triggers the bug.

### How MemSage points to the problem

The user sees, in one report, that `lin1`'s saved copy for adapter `default` is inactive, that its
weight and bias are frozen although they should train, and that no optimizer holds them. MemSage's
remedy line names the likely trigger directly: check which adapter is active after `delete_adapter`
or `set_adapter`. Following that, the user finds that the wrapper's active-adapter list is empty
after the fallback, which leads to the early return in `ModulesToSaveWrapper.delete_adapter`, which skips the
fallback `set_adapter(...)`. The upstream fix (PR #3743) performs that fallback before returning.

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
`lin.lora_B.other.weight` are trainable but in no optimizer group (outcome `missing`, coverage
measured), on the fix parent and on the 0.20.0 release.

### How it was run

`memsage preflight --torch` with a training-intent contract that requires exactly the two `other`
LoRA weights to be in one complete optimizer, then `memsage report --json`. The October 15-16 runs
used the earlier command form (`preflight run --checks E11`). CPU only.

| | |
|---|---|
| MemSage | 1.19.3, MemSage build `e88efde6` (2026-10-25); MemSage build `16704b9f` (packaged runs, 2026-10-16) |
| Python | CPython 3.14.4 |
| PyTorch | 2.9.1+cpu |
| Libraries | PEFT fix parent `15c0feda` and 0.20.0 (bug), fix commit `fe85c550` and 0.21.0 (fixed); transformers 5.17.0, accelerate 1.15.0 |
| Hardware | CPU only, Intel Core Ultra 9 285K |

### memsage run report

Not run for this case.

### memsage preflight report

MemSage build `e88efde6`, 2026-10-25, `memsage preflight --training` (the earlier name of
`--torch`), one launch on the PEFT fix parent `15c0feda`. Only the JSON report was kept; the
rendered text report was not. From `memsage report --json`: the status of every check, then E11
with its outcome and its two missing entries (process and scope bookkeeping left out).

```json
{
  "verdict": "warn",
  "checks": [
    {"id": "sequence_truncation", "status": "skip", "coverage_state": "inconclusive", "message": "Truncation was not checked: no comparable observations."},
    {"id": "lora_targets", "status": "skip", "coverage_state": "inconclusive", "message": "LoRA targets were not checked; base weights not quantized (plain fp32, 0.3 KiB)."},
    {"id": "E11_OPTIMIZER_MEMBERSHIP", "status": "warn", "coverage_state": "measured", "message": "Optimizer membership gaps were observed on 2 retained parameter/rank entries."},
    {"id": "E9_UPDATE_ELIGIBILITY", "status": "skip", "coverage_state": "inconclusive", "message": "Update eligibility was not checked."},
    {"id": "sharding_redundancy", "status": "skip", "coverage_state": "not_checked", "message": "No sharding claim: the run is not sharded."},
    {"id": "phase_memory", "status": "pass", "coverage_state": "partial", "message": "Phase memory was measured; no comparable regression was established."},
    {"id": "cuda_oom", "status": "skip", "coverage_state": "inconclusive", "message": "B8 could not confirm its window: closed_before_exit Note: Torch 2.9.1+cpu is not among B8's tested versions (2.14.1+cu130)."}
  ],
  "E11_OPTIMIZER_MEMBERSHIP": {
    "status": "warn",
    "coverage_state": "measured",
    "message": "Optimizer membership gaps were observed on 2 retained parameter/rank entries.",
    "remedy": "Create the optimizer after the trainable parameters are final (for PEFT: after load_adapter/set_adapter), or add these parameters to it.",
    "evidence": {
      "outcome": "missing",
      "missing": [
        {
          "adapters": [],
          "alias_count": 1,
          "aliases": ["lin.lora_A.other.weight"],
          "dtype": "torch.float32",
          "equivalent_update_declared": false,
          "gradient_arrival_observed": false,
          "last_gradient_microstep": null,
          "latest_gradient_arrival_observed": true,
          "latest_gradient_microstep": 5,
          "logical_bytes": 64,
          "microsteps": 0,
          "module": "lin.lora_A.other",
          "name": "lin.lora_A.other.weight",
          "numel": 16,
          "optimizer_group_count": 0,
          "optimizer_groups": [],
          "phase": "train",
          "rank": 0,
          "requires_grad": true,
          "role": "base",
          "sample_index": 1,
          "shape": [2, 8]
        },
        {
          "adapters": [],
          "alias_count": 1,
          "aliases": ["lin.lora_B.other.weight"],
          "dtype": "torch.float32",
          "equivalent_update_declared": false,
          "gradient_arrival_observed": false,
          "last_gradient_microstep": null,
          "latest_gradient_arrival_observed": true,
          "latest_gradient_microstep": 5,
          "logical_bytes": 64,
          "microsteps": 0,
          "module": "lin.lora_B.other",
          "name": "lin.lora_B.other.weight",
          "numel": 16,
          "optimizer_group_count": 0,
          "optimizer_groups": [],
          "phase": "train",
          "rank": 0,
          "requires_grad": true,
          "role": "base",
          "sample_index": 1,
          "shape": [8, 2]
        }
      ],
      "missing_count_across_rank_reports": 2,
      "samples": 8
    }
  }
}
```

Key lines:

- `"E11_OPTIMIZER_MEMBERSHIP": "warn"`, coverage `measured`: "Optimizer membership gaps were
  observed on 2 retained parameter/rank entries."; the only check that warns.
- `"outcome": "missing"` with `lin.lora_A.other.weight` and `lin.lora_B.other.weight`, each
  `"requires_grad": true` and `"optimizer_group_count": 0`: the adapter the user loaded with
  `is_trainable=True` is trainable but in no optimizer.
- `"latest_gradient_arrival_observed": true`, `"latest_gradient_microstep": 5`: both received
  gradients through step 5 (the entry itself is from sample 1, at bind, before any backward, hence
  `"gradient_arrival_observed": false`).
- `"lora_targets": "skip"`: E8 could not judge this PEFT version (its matcher supports only 0.18.1
  and 0.21.0).

### How MemSage points to the problem

The user sees that the two parameters of the adapter they loaded with `is_trainable=True` are
trainable and receive gradients, yet are in no optimizer group. Because these are exactly the
parameters the user asked to train, the report points at the step between loading the adapter and
building the optimizer; checking `requires_grad` right after `load_adapter` shows the requested
adapter frozen and `default` trainable. The fix is a PEFT version with PR #3495 (0.21.0); in the
buggy versions the problem is masked when `set_adapter` is called before the optimizer is built.

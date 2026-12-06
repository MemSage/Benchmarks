# Unsloth: vision LoRA of a Gemma4 model never trains under Unsloth gradient checkpointing

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | unsloth 2026.4.4 with unsloth_zoo 2026.4.6, transformers 5.5.0, PEFT 0.19.0, TRL 0.23.0 |
| Upstream report | [unslothai/unsloth#5039](https://github.com/unslothai/unsloth/issues/5039) (closed 2026-04-20) |
| Fix / control | [unsloth-zoo PR #596](https://github.com/unslothai/unsloth-zoo/pull/596), merge `411cdc39` (2026-04-16); the control is the 2026.4.6 wheel with this PR's diff applied |
| MemSage status | Reported |

### Summary

A user asks Unsloth to fine-tune the vision layers of a Gemma4 vision-language model with LoRA
(`finetune_vision_layers=True`, `use_gradient_checkpointing="unsloth"`). Training runs without an
error or warning and the loss goes down, but only the language LoRA changes: all 28 vision-tower
LoRA parameters have `grad None` at every step and 0 of 28 change (3 of 3 seeds). With the fix the
vision LoRA trains in 3 of 3 seeds.

### Root cause

`unsloth_zoo.peft_utils.requires_grad_for_gradient_checkpointing` registers its `requires_grad` hook
only on the module that leads to the *first* trainable parameter. `Gemma4Model` creates
`language_model` before `vision_tower`, so the hook lands on the input embeddings
(`requires_grad_post_hook` on `base_model`). The vision encoder's checkpointed layers receive inputs
with `requires_grad=False`, Unsloth's checkpoint function returns no gradient for them, and the
vision LoRA weights inside get `grad None`. The fix registers one hook per top-level module that
holds trainable parameters; with it a second hook appears, `requires_grad_pre_hook` on
`base_model.model.model.vision_tower.encoder`.

```python
model, processor = FastVisionModel.from_pretrained(MODEL, load_in_4bit=False, dtype=torch.bfloat16,
                                                   use_gradient_checkpointing="unsloth")
model = FastVisionModel.get_peft_model(model, finetune_vision_layers=True, finetune_language_layers=True,
                                       ..., use_gradient_checkpointing="unsloth")
```

### Reproduction

- A randomly initialized Gemma4 model built from the configuration and tokenizer of
  `google/gemma-4-E2B-it`, with 2 vision and 2 language layers (43.7 M parameters); the children
  order that decides where the hook goes is the same as in the reported model.
- 16-bit loading, LoRA r=8 on all linear layers, a plain loop with `torch.optim.AdamW` over the
  trainable parameters, one synthetic 224x224 image and one short chat turn, 5 optimizer steps,
  seeds 7, 11 and 23.
- Deviations from the report: not Gemma4-26B-A4B (does not fit the 32 GB GPU); no 4-bit loading,
  `SFTTrainer`, Unsloth's collator or `adamw_8bit`; torch 2.9.1+cu128 instead of 2.10.0.
- Environment: NVIDIA RTX PRO 4500 Blackwell, driver 615.71, Python 3.12, torch 2.9.1 (cu128),
  xformers 0.0.33.post2.

### Measured impact

Without MemSage, 3 seeds per variant:

| Variant | Vision LoRA `grad None` | Vision LoRA changed (A, B) | Language LoRA changed (A, B) |
|---|---|---|---|
| bug (zoo 2026.4.6) | 28/28 at all 5 steps | 0/14, 0/14 | 14/14, 14/14 |
| fixed (+ PR #596) | 0/28 | 14/14, 14/14 | 14/14, 14/14 |
| bug, checkpointing off (observation) | 0/28 | 14/14, 14/14 | 14/14, 14/14 |

The bug needs Unsloth gradient checkpointing: with it off, the vision LoRA trains.

### Limitations

- One small random model; the 26B-A4B model, 4-bit loading, `SFTTrainer` and multi-GPU were not
  tested.
- Which unsloth_zoo release first contains the fix was not checked.

## Part 2: MemSage report

### Verdict

**Reported.** In a rerun (2026-11-23, one bug launch) under
`memsage preflight --torch`, the update-eligibility check (E9) warned on exactly the 28 vision LoRA
parameters and on none of the 28 language LoRA parameters. On an earlier MemSage build
no check reported the bug.

### How it was run

`memsage preflight --torch --no-auto-bind --steps 5` with a training-intent contract (the 28 vision
and 28 language LoRA parameters must train and be in the bound optimizer `main`), the workload
binding model and optimizer itself, then `memsage report --json`.

| | |
|---|---|
| MemSage | rerun 2026-11-23; 2026-11-13, built without GPU capture analysis |
| Python | 3.12 |
| PyTorch | 2.9.1 (cu128) |
| Libraries | unsloth 2026.4.4, unsloth_zoo 2026.4.6 (bug) and 2026.4.6 + PR #596 (fixed), transformers 5.5.0, PEFT 0.19.0, TRL 0.23.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell |

### memsage run report

Not run for this case.

### memsage preflight report

2026-11-23, `memsage preflight --torch --no-auto-bind --steps 5`, one bug
launch. Excerpt as recorded; the full report was not kept. Neither the rendered text nor the
`--json` output of this rerun is in the case's evidence or in the run directories searched; the
recorded result is: E9 warned on the bug arm and named exactly the 28 vision LoRA parameters as
expected to train but never getting a gradient (never eligible for an update).

Key lines (from the recorded result):

- E9 `warn` on the bug launch: the check that reports parameters expected to train that never got
  a gradient.
- The 28 parameters it names are exactly the vision-tower LoRA parameters; none of the 28 language
  LoRA parameters is named.

### memsage preflight report: rerun on main, 2026-12-06

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-06, with MemSage's GPU analysis built in. **No result:** the run reached no training step before preflight's 600 s no-step guard, and printed no error. It stopped after `torch.compile` had started its 24-process worker pool. So E9 did not run, and this run says nothing about the case.

### How MemSage points to the problem

The user sees that exactly the vision-tower LoRA parameters, and none of the language LoRA, never
became eligible for an update. A split along the vision/language boundary points at something that
cuts the vision tower out of backward, and with Unsloth gradient checkpointing on, the
`requires_grad` hooks Unsloth registers are the candidate; inspecting them shows a hook only on the
input embeddings. unsloth-zoo PR #596 adds a hook per top-level module.

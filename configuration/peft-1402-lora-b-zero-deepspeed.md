# PEFT + DeepSpeed ZeRO-2: the vision tower's LoRA `lora_B` stays zero under gradient checkpointing

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | Hugging Face PEFT 0.21.0, DeepSpeed 0.20.0 (ZeRO stage 2), torch 2.13.0+cpu, transformers 5.17.0 |
| Upstream report | [huggingface/peft#1402](https://github.com/huggingface/peft/issues/1402) "LoRA adapters weights remain zero after training with deepspeed" (2024-01-27; closed after a workaround) |
| Fix / control | No upstream fix. Control: the workaround from the thread, the same input-requires-grad forward hook also on the vision tower's lowest module |
| MemSage status | Detected |

### Summary

A user asks for LoRA on every `q`/`v` projection of a multimodal model, trained with gradient
checkpointing, and the framework silently trains only the text side. The vision tower's `lora_B` is
exactly 0 after 60 steps while the text adapters train and the loss falls by about 80%. The adapters
are trainable and in the optimizer; nothing fails.

### Root cause

Reentrant `torch.utils.checkpoint` runs a checkpointed segment with autograd only if one of its
tensor inputs requires grad. With a frozen base, transformers' `enable_input_require_grads` makes the
text input require grad through a forward hook on `get_input_embeddings()`. The vision tower gets no
such hook, so its checkpointed blocks see no input that requires grad. PyTorch warns "None of the
inputs have requires_grad=True. Gradients will be None", and the LoRA layers in those blocks never
receive a gradient. The workaround in the thread adds the same hook on the vision tower's lowest
module.

### Reproduction

- A tiny, randomly initialized two-tower model, LoRA r=4 on every `q`/`v`, frozen base, reentrant
  checkpointing in both towers, the input-requires-grad hook only on the text embeddings; 60 steps,
  lr 0.01, DeepSpeed ZeRO-2 at world size 1.
- Control: the same hook also on the vision tower's `patch_embed`.
- Deviations from the report: a stand-in model (no IDEFICS weights, no `Trainer`); torch 2.13.0,
  PEFT 0.21.0 and DeepSpeed 0.20.0 instead of the report's torch 2.0.1, PEFT 0.7.1 and DeepSpeed
  0.12.4; CPU. The same loss of vision
  gradients also happens with plain AdamW, without DeepSpeed.
- Environment: CPU only, CPython 3.14, torch 2.13.0+cpu.

### Measured impact

Without MemSage, ZeRO-2, 60 steps:

| Arm | Seeds | Vision `lora_B` max \|value\| | Text `lora_B`, smallest max \|value\| | Loss first → last |
|---|---|---|---|---|
| bug | 7, 8, 9 | 0.0, 0.0, 0.0 | 0.503, 0.486, 0.472 | 4.376→0.960, 4.277→0.823, 4.406→0.856 |
| control | 7, 8, 9 | 0.366, 0.327, 0.366 | 0.456, 0.493, 0.499 | 4.376→0.869, 4.277→0.814, 4.406→0.778 |

### Limitations

- A stand-in model on CPU, world size 1, ZeRO stage 2 only; ZeRO-3, several ranks and GPUs were not run.
- That the reporter's notebook has the same cause is the thread's diagnosis; the notebook could not be read.

## Part 2: MemSage report

### Verdict

**Detected.** Under `memsage preflight --torch` with DeepSpeed ZeRO-2, the update-eligibility check
(E9, "Trainable parameters that never got a gradient") warns on the bug and names exactly the 8 LoRA
parameters of the vision tower. On the control, run on the same MemSage build, E9 passes with
measured coverage. On an earlier MemSage build no check reported the bug.

### How it was run

`memsage preflight --torch --no-auto-bind --steps 60 --seconds 300 --contract intent.json`, where the
training-intent contract declares all 16 LoRA parameters as expected to train in optimizer `main`; the workload binds the
PEFT model and DeepSpeed's optimizer; then `memsage report --json`. One launch per arm, seed 7,
2026-12-06, on one MemSage build.

| | |
|---|---|
| MemSage | 2026-12-06 build of memsage-core `main` |
| Python | CPython 3.14.10 |
| PyTorch | 2.13.0+cpu |
| Libraries | PEFT 0.21.0, DeepSpeed 0.20.0, transformers 5.17.0, accelerate 1.15.0 |
| GPU | none (CPU only) |

### memsage run report

Not run for this case.

### memsage preflight report

Bug, seed 7 (vision `lora_B` 0.0 after 60 steps, loss 4.376 → 0.960), the end of the launch's
standard error, with the output directory written as `<output>`:

```text
preflight: WARN
  [warn] Trainable parameters that never got a gradient
      Parameters expected to train were never eligible for an update.
        vision.blocks.0.q.lora_A.default.weight
        vision.blocks.0.q.lora_B.default.weight
        vision.blocks.0.v.lora_A.default.weight
        vision.blocks.0.v.lora_B.default.weight
        vision.blocks.1.q.lora_A.default.weight
        vision.blocks.1.q.lora_B.default.weight
        vision.blocks.1.v.lora_A.default.weight
        vision.blocks.1.v.lora_B.default.weight
      Checked over 60 steps (60 microsteps, 10.2 s).
      -> Find why each listed parameter has no gradient at its optimizer's steps, or declare it frozen, conditional or updated by another path.
  [skip] 2 checks not decided (why: --json): Requested optimizations that did not run; Losses, gradients and parameter updates with no learning signal
preflight advisory reports: <output>
```

Control, seed 7 (vision `lora_B` max \|value\| 0.366, loss 4.376 → 0.869): the launch prints no
warning, and the report's verdict is `pass`. Its E9: "Every expected parameter was eligible for an
update on all reported processes." (`pass`, coverage `measured`).

Key lines:

- `[warn] Trainable parameters that never got a gradient`: E9, the only check that warns.
- `Parameters expected to train were never eligible for an update.` followed by the `lora_A` and
  `lora_B` of `q` and `v` in both vision blocks: exactly the 8 vision adapters; none of the 8 text
  adapters is listed.
- `Checked over 60 steps (60 microsteps, 10.2 s).`: every step of the run was judged.

### How MemSage points to the problem

The user sees that exactly the vision tower's LoRA parameters never got a gradient while the text
tower's did, although all of them are trainable and in the optimizer. That says the vision blocks are
not on the backward path, which leads to their reentrant checkpointing: no input of those blocks
requires grad, so autograd skips them. The remedy is the thread's workaround, an input-requires-grad
hook on the vision tower's first module, or non-reentrant checkpointing.

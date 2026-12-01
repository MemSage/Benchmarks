# minGPT: `Trainer.run()` keeps the step's logits in a dead local

[← gpu-dead-references](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU memory held by dead references |
| Application | minGPT at `37baab71` (karpathy/minGPT, last commit 2023-01-08) |
| Upstream report | None. Code: [minGPT `mingpt/trainer.py` line 93](https://github.com/karpathy/minGPT/blob/37baab71b9abea1b76ab957409a1cc2fbfba8a26/mingpt/trainer.py#L93) |
| Fix / control | No upstream fix. The control is the one-line workaround `del logits` after the forward |
| MemSage status | Reported |

### Summary

minGPT's training loop binds the model's logits to a local and never reads it again. The local is
the tensor's last owner, so the full fp32 (batch, block, vocab) logits stay allocated through
backward, gradient clipping, the optimizer step and the next forward. In the reproduction that is
785 MiB on top of every step's peak: 4,636.3 MiB against 3,850.3 MiB with `del logits`, with
bit-identical losses. The memory is bounded (one logits tensor), not growing.

### Root cause

```python
# mingpt/trainer.py, Trainer.run() (karpathy/minGPT 37baab71)
logits, self.loss = model(x, y)

# backprop and update the parameters
model.zero_grad(set_to_none=True)
self.loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_norm_clip)
self.optimizer.step()
```

The loss does not need the logits: `GPT.forward` computes `F.cross_entropy(...)` on them, and
cross-entropy's log-softmax saves its output, not its input. Only the frame local `logits` keeps the
tensor alive, until the next `logits, self.loss = model(x, y)` rebinds the name.

### Reproduction

- minGPT's real `Trainer.run()` and `GPT`: `gpt-mini` (6 layers, 6 heads, n_embd 192) with GPT-2's
  vocabulary (50,257) and block size 512, minGPT's own AdamW groups and gradient clipping, batch 8,
  8 optimizer steps. The fp32 logits are 8 x 512 x 50,257 x 4 B = 823,410,688 B (785.3 MiB).
- Bug: the trainer as published. Control: the same source with `del logits` inserted after the
  forward line.
- Deviations: GPT-2's vocabulary and this model size instead of minGPT's examples; seeded random token
  ids instead of a text dataset; `num_workers=0` instead of minGPT's default 4 (the peaks are the same
  with workers).
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, Triton 3.8.0,
  CPython 3.12.15.

### Measured impact

Measured without MemSage; identical in every launch (3 per variant).

| | Bug | Control (`del logits`) |
|---|---|---|
| Peak allocated | 4,861,501,440 B (4,636.3 MiB) | 4,037,320,704 B (3,850.3 MiB) |
| Peak reserved | 5,298 MiB | 4,512 MiB |
| Allocated after every step | 1,250,759,168 B | 426,578,432 B |
| Final loss (step 8) | 10.862637519836426 | 10.862637519836426 |

Both differences are 824,180,736 B (786.0 MiB): the logits' 823,410,688 B in one allocator block.

### Limitations

- One model size, one batch, fp32, one host, one torch version.
- The control is a workaround; minGPT has no upstream fix.
- The runs were on a shared machine with other jobs on the GPU.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` names the dead `logits` (785.3 MiB) at `trainer.py:97` in
`Trainer.run`, held through backward of step 2 at the step's peak, and gives the fix: `del` the name
after its last use. On the `del logits` control it makes no claim. `memsage run --torch` measures both
peaks exactly in backward (4,636.3 against 3,850.3 MiB) and lists the lm_head output as a 785.3 MiB
call site on the bug only; by design it does not judge whether a reference is dead.

### How it was run

`memsage preflight --torch` and `memsage run --torch`, one launch per variant and mode, 2026-11-22.
Earlier `run --torch` verifications: 2026-11-11 (3 launches per variant) and 2026-11-14 (bug, 1 launch).

| | |
|---|---|
| MemSage build | `504d6cfb` (1.0.0, a MemSage development build) on 2026-11-22; `3ec0e62e` on 2026-11-11; `11ecb644a` on 2026-11-14 |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0; minGPT `37baab71` |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### What MemSage reported on the bug

`preflight --torch` (dead-reference check, B14):

| | |
|---|---|
| Name | `logits` |
| Size | 785.3 MiB |
| Site | `trainer.py:97` in `Trainer.run` (the `self.loss.backward()` line) |
| Held | through backward of step 2, at the step's peak |
| Fix | `del` the name after its last use |

`run --torch`:

| | |
|---|---|
| GPU peak | 4,636.3 MiB, exact, step 2 in backward |
| Call site for the logits | `Linear.forward:134 (torch) <- GPT.forward:273 <- Trainer.run:93`, 823,410,688 B (785.3 MiB), ACTIVATION, 17% of the peak |
| Other sites at the peak | cross-entropy output, `LogSoftmaxBackward0`, `NllLossBackward0` (785.3 MiB each), attention dropout (360 MiB) |
| Badge | `NO SUSTAINED GROWTH`, no finding |

### How MemSage points to the problem

The `preflight` warning names the variable (`logits`), the function and line where it is still held
(`Trainer.run`, `trainer.py:97`, the backward call), its size (785.3 MiB) and that it is held at the
step's peak. That points the user straight at the forward line that binds `logits` and never reads it
again, and the warning's own remedy, `del` after its last use, is the fix that lowers the peak by the
same 786 MiB.

### Control

- `preflight --torch`: the dead-reference check ran and made no claim.
- `run --torch`: exact peak, 3,850.3 MiB, in backward; the lm_head site is absent.

### What the report does and does not say

- `preflight` names the variable, its size, the line where it is held and the remedy.
- `run` alone shows the logits only as an ordinary-looking 785 MiB ACTIVATION site; nothing in run mode
  says the tensor is no longer needed.
- The `preflight` result is one launch per variant.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-11 | `3ec0e62e` | bug and control without MemSage, 3 each | 6/6 reproduced, identical bytes |
| 2026-11-11 | `3ec0e62e` | `run --torch`, 3 per variant | exact peak in backward 3/3 each, all 8 steps captured |
| 2026-11-14 | `11ecb644a` | `run --torch`, bug x1 | exact peak, step 2, backward |
| 2026-11-22 | `504d6cfb` | `run --torch`, 1 per variant | exact peaks, 4,636.3 and 3,850.3 MiB |
| 2026-11-22 | `504d6cfb` | `preflight --torch`, 1 per variant | bug: `logits` named; control: no finding |

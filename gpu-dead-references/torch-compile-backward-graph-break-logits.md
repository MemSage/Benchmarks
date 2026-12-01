# PyTorch: `loss.backward()` inside a compiled function keeps the logits alive

[← gpu-dead-references](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU memory held by dead references |
| Application | PyTorch 2.14.1+cu130 (`torch.compile` / Dynamo) |
| Upstream report | [pytorch/pytorch#122512](https://github.com/pytorch/pytorch/issues/122512), open since 2024-03-22 (reported on torch 2.2.0) |
| Fix / control | No fix. [PR #122658](https://github.com/pytorch/pytorch/pull/122658) (landed as `09cb42ce`) deletes Dynamo's `graph_out_N` after a graph break; its author says in the issue that it does not solve this. The control is the reporter's own comparison: `loss.backward()` outside the compiled function |
| MemSage status | Reported |

### Summary

When a `torch.compile`d function runs the forward, the loss and `loss.backward()`, and the model's
forward ends in a graph break, Dynamo resumes the compiled code after the break in a generated
function. That function receives the logits as an argument and keeps them until it returns, so
through the whole backward. `del logits` in the user's code cannot reach it. Here the bug holds
128.0 MiB more than the control during backward (169.0 against 41.0 MiB above the resting allocation),
but on torch 2.14.1 the whole-run peak differs by only 16.4 MiB (1,000.2 against 983.9 MiB).

### Root cause

A maintainer's explanation in the issue: Dynamo graph-breaks at `.backward()`, and the code after the
break still holds `logits`. In the reproduction, the generated resume function
`torch_dynamo_resume_in_fused_forward_and_loss_and_backward_at_127` receives the model call's result,
the bf16 logits, as `___stack1` and holds it until it returns. A holder probe during backward found
`___stack1` holding a bf16 [8, 2048, 4096] tensor with the break, no frame holding one without it, and
the user's `logits` holding it in eager mode.

On torch 2.14.1 the compiled loss saves the bf16 logits for its own backward (the reporter's torch 2.2
saved the fp32 log-softmax instead), so both variants hold the logits at the run's peak, inside that
backward. The extra 128 MiB is held only after it, through the rest of the backward.

### Reproduction

- The reporter's two functions, verbatim apart from bf16 autocast: `fused_forward_and_loss_and_backward`
  (bug, backward inside the compiled function) and `fused_forward_and_loss` compiled with
  `loss.backward()` after it returns (control).
- The reporter's model was not published; it is rebuilt from the shapes in the reporter's
  `TORCH_LOGS=aot_graphs` attachments: vocabulary 4096, hidden 512, 2 layers, 4 heads of 128, parallel
  attention and SwiGLU MLP, untied 4096 x 512 head; batch 8 of 2048 tokens; AdamW; 8 steps.
- Deviations: no rotary embeddings, SDPA attention, affine LayerNorm; one explicit
  `torch._dynamo.graph_break()` after the head instead of the reporter's many breaks (it matches the
  reporter's last break, the one that leaves the logits in the resume frame); eager AdamW; torch 2.14.1
  on an RTX PRO 4500 instead of 2.2.0 on an A40.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, Triton 3.8.0,
  CPython 3.12.15.

### Measured impact

Measured without MemSage; identical in every launch (3 per variant).

| | Bug | Control |
|---|---|---|
| Peak allocated | 1,048,812,544 B (1,000.2 MiB) | 1,031,642,624 B (983.9 MiB) |
| Peak reserved | 1,044 MiB | 1,108 MiB |
| Held at the head's weight gradient (steps 2-8) | 169.0 MiB | 41.0 MiB |
| Allocated after every step from step 2 | 198,873,088 B | 198,873,088 B |

The held difference, 128.0 MiB, is the bf16 logits (8 x 2048 x 4096 x 2 B).

Four-step triage runs (peak allocated): in eager mode `del logits` saves exactly 134,217,728 B, as in
the report; compiled without a graph break in the model, nothing is held (857.6 MiB fused, 858.5 MiB
separate); compiled with the break, `del logits` moved the peak by 0.5 MiB (999.4 to 999.9 MiB).

### Limitations

- The model is a reconstruction from logged shapes and the graph break is explicit; whether the
  reporter's own graph break still occurs on torch 2.14.1 is unknown.
- On torch 2.14.1 the hold costs only 16.4 MiB of the whole-run peak at these shapes; the evidence
  for the bug is the hold during backward, not the peak.
- The control is the reporter's comparison, not a fixed PyTorch.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` warns that 128.0 MiB is held by `torch.compile`'s resume
frame after a graph break (`___stack1`), not by the user's code, through backward of step 2. It names
the call where the break surfaces (`scenario.py:127`, `logits = model.forward(input_ids)`), says that
`del` cannot free it, and gives the remedy: call `loss.backward()` outside the compiled function, or
remove the graph break. On the control it makes no claim. `memsage run --torch` measures both peaks
exactly in backward; by design it does not judge whether a reference is dead.

### How it was run

`memsage preflight --torch`, one launch per variant, 2026-11-23, run directly on the workload, not
through the case's controller; preflight stopped each at step 5 of 8, so the workload's own checks
did not run. `memsage run --torch`: 3 launches per variant on 2026-11-11, and the bug once on
2026-11-14.

| | `preflight`, 2026-11-23 | `run`, 2026-11-11 |
|---|---|---|
| MemSage build | `f6c62773` (1.0.0, a MemSage development build) | `3ec0e62e` (1.0.0) |
| Python | CPython 3.12.8 | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 | 2.14.1+cu130 |
| Libraries | Triton 3.8.0 | Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### What MemSage reported on the bug

`preflight --torch`, rendered:

```text
Model bound automatically: Model and AdamW (custom loop; found by the optimizer's parameters, since no call of the model was seen outside compiled code).
[warn] GPU memory held only by dead Python references
    128.0 MiB is held by torch.compile's resume frame after a graph break, not by your code, held through backward of step 2, and by nothing else at its end (this call's peak 1,056.5 MiB):
    ___stack1 (128.0 MiB)  in torch_dynamo_resume_in_fused_forward_and_loss_and_backward_at_127, passed in by Dynamo at the graph break at scenario.py:127 (`logits = model.forward(input_ids)`)
    -> `del` cannot free it: torch.compile's generated resume function holds it, not a name in your code, until the compiled function returns. Call loss.backward() outside the compiled function, or remove the graph break at scenario.py:127. TORCH_LOGS=graph_breaks shows why the function breaks.
```

- 134,217,728 B, the logits exactly; the check ran with 18 inspections. The report marks the hold as
  not at the step's peak.
- `scenario.py:127` is the call the break surfaces at; the `graph_break()` itself is inside the
  model's forward (`scenario.py:104`).
- The peak under preflight was 1,056.5 MiB, not the 1,000.2 MiB measured without it; the difference was
  not investigated.

`run --torch`: exact GPU peak 1,000.2 MiB in backward; the per-phase total is 0.5% below the peak
(allocator block rounding). A 134,217,728 B INTERMEDIATE call site at the resume frame appears in both
variants. `NO SUSTAINED GROWTH`, no finding.

### How MemSage points to the problem

The warning says outright that the memory is held by `torch.compile`'s generated resume frame, not by
any name in the user's code, and names the line where the graph break surfaces. That explains why
`del logits` does not help, which is what the upstream reporter observed, and it gives the two fixes
that work: move `loss.backward()` out of the compiled function (the reporter's own comparison, which
holds nothing) or remove the graph break, with `TORCH_LOGS=graph_breaks` to find its cause.

### Control

- `preflight --torch`: `preflight: no findings`; the dead-reference check ran (18 inspections). Its
  evidence holds one 32.0 MiB `___stack0` in a resume frame of a layer's forward, below the check's
  64 MiB floor. Peak under preflight 1,027.3 MiB.
- `run --torch`: exact peak, 983.9 MiB, in backward; the resume-frame site appears here too.

### What the report does and does not say

- It names the holder (the resume frame's `___stack1`), its size, the surfacing line and a remedy that
  works, and it does not suggest `del`.
- It reports the hold as through backward, not at the step's peak, which matches the measured
  16.4 MiB peak difference.
- It names the call where the break surfaces, not the `graph_break()` inside the model.
- One `preflight` launch per variant, on a different Python patch version from the case's pin, and the
  workload's own checks did not run under it.
- Earlier builds gave no finding: on 2026-11-14 the stock `preflight` did not bind the model (it is
  only called inside compiled code), and with a manual bind it reported no dead reference.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-11 | `3ec0e62e` | bug and control without MemSage, 3 each | 6/6 reproduced, identical bytes |
| 2026-11-11 | `3ec0e62e` | `run --torch`, 3 per variant | exact GPU peak 3/3 each, all 8 steps captured; per-phase total 0.5% below it |
| 2026-11-14 | `11ecb644a` | `run --torch` and `preflight --torch`, bug x1 each | exact peak; `preflight` no finding |
| 2026-11-23 | `f6c62773` | `preflight --torch`, 1 per variant | bug: resume-frame hold of 128.0 MiB reported; control: no findings |

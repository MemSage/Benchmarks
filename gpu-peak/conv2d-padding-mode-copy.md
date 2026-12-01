# PyTorch: `Conv2d` with a non-zero `padding_mode` keeps a padded copy for backward

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130, Triton 3.8.0 (issue reported on 2.3.1) |
| Upstream report | [pytorch/pytorch#130614](https://github.com/pytorch/pytorch/issues/130614), open; no fix PR |
| Fix / control | Control: `padding_mode='zeros'`, the report's comparison. Extra variant: a custom `autograd.Function` that saves the unpadded input and redoes `F.pad` in backward, as a collaborator proposed |
| MemSage status | Reported |

### Summary

`nn.Conv2d` with `padding_mode='replicate'` (also `'reflect'`, `'circular'`) calls `F.pad(input, ...,
mode)` and then a padding-0 convolution. The padded input is a new tensor, 32 x 64 x 258 x 258 fp32 =
545,292,288 B here, and autograd saves it for the convolution's backward, so it lives from forward
until that layer's backward. With `'zeros'` the padding is implicit in the kernel. Four stacked layers
peak at 6,200.0 MiB against 4,103.8 MiB with `'zeros'`. Nothing is retained across steps.

### Root cause

The non-zero padding modes go through an explicit `F.pad` before a padding-0 convolution, and the
convolution saves its (padded) input for backward. A maintainer would accept a PR (2024-07-12); the
proposed change is to save the unpadded input and redo the pad in backward.

### Reproduction

- The report trains one `Conv2d(64, 64, kernel_size=3, padding=1)` on a (32, 64, 256, 256) fp32 input
  with Adam for one step. The workload stacks four such layers and runs 8 Adam steps on the same
  input, loss `out.sum()`.
- Bug: `padding_mode='replicate'`. Control: `'zeros'`. Recompute: `'replicate'` through the proposed
  save-unpadded `autograd.Function` (same numerics as the bug).
- Deviations: four layers instead of one (with one layer the recompute variant cannot be told apart);
  8 steps; Linux and an RTX PRO 4500 instead of Windows and an RTX 4090; torch 2.14.1 instead of 2.3.1.
  With one layer, triage reproduced the report's difference to the byte (+553.7 MB).
- Runtime: CPython 3.12.15, torch 2.14.1+cu130, triton 3.8.0.

### Measured impact

Without MemSage, identical in every launch:

| | bug (`replicate`) | control (`zeros`) | recompute |
|---|---|---|---|
| peak allocated | 6,501,161,984 B (6,200.0 MiB) | 4,303,182,848 B (4,103.8 MiB) | 4,865,285,120 B (4,639.9 MiB) |
| peak reserved | 7,758 MiB | 5,136 MiB | 5,690 MiB |
| above the control | 2,197,979,136 B | | 562,102,272 B |

The bug's excess is four padded copies (2,181,169,152 B) plus 16.8 MB of other differences; the
recompute variant's is one transient copy plus the same 16.8 MB. All variants keep 538,646,528 B
between steps.

### Limitations

- One shape, one dtype (fp32), one padding mode (`'replicate'`), one host, one torch version.
- The controls are the report's comparison and an unmerged proposal, not a fixed PyTorch.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported the exact GPU peak, 6,200.0 MiB, in backward, and named
the padding as its largest site: `pad:5849`, 2,080.1 MiB. It gives no warning that the peak is too
high; the excess over `padding_mode='zeros'` shows by comparison with the control.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25. The controls were not rerun.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

Earlier record (2026-11-10): `memsage run --torch`, MemSage build `95c86a8d` (1.0.0), stock build with
MemScope analysis, driver 615.71.09.

### What MemSage reported on the bug

- GPU peak 6,200.0 MiB, exact, in backward (step 2).
- Largest site `pad:5849`, 2,080.1 MiB: the padded copies made by `F.pad` and saved for backward.
- Memory left after each step is flat; no growth.

On the earlier build (2026-11-10) the same peak and phase were reported, but the copies were not a
site of their own: the largest site was the training-step line in the workload (3,096.1 MiB, 50%),
whose excess over the control (1,536.0 MiB) was exactly three padded copies.

### How MemSage points to the problem

The report places the peak in backward and names `pad:5849` (2,080.1 MiB) as its largest site. Memory allocated by `F.pad` and still alive in backward tells a user that the convolution's padded input is being saved, which happens only with a non-`'zeros'` `padding_mode`. Switching to `'zeros'`, or saving the unpadded input and padding again in backward, removes the copies.

### Control

Not rerun on 2026-11-25. In the 2026-11-10 record:

| | bug | control (`zeros`) | recompute |
|---|---|---|---|
| GPU peak | equal to the workload | equal | equal |
| peak step and phase | step 2, backward | step 2, backward | step 2, backward |
| launches | 3/3 | 3/3 | 1/1 |

The phase does not separate the variants; the peak bytes and sites do.

### What the report does and does not say

- It gives the exact peak in backward and names `F.pad` as where the largest share was allocated.
- It does not say the padded input is saved for the convolution's backward, or that `'zeros'` or a
  recompute avoids it; the verdict is about growth (`NO SUSTAINED GROWTH`) and names no finding.

### Verification record

| Date | Mode | Launches | Outcome |
|---|---|---|---|
| 2026-11-25 | `memsage run --torch`, bug | 1 | exact peak in backward; `pad:5849` 2,080.1 MiB |
| 2026-11-10 | no MemSage, bug / control / recompute | 3 / 3 / 1 | 7/7 reproduced, identical bytes |
| 2026-11-10 | `memsage run --torch`, bug | 3 | exact peak in backward 3/3, capture complete |
| 2026-11-10 | `memsage run --torch`, control / recompute | 3 / 1 | exact peak 4/4, capture complete |

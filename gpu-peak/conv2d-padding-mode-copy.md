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
high.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch` on the bug program, one launch, 2026-11-25, MemSage build `30fe9325`. The
text below is `memsage report` on that capture.

```text
memsage · torch · overhead not measured   collector 25.6 ms CPU/s, peak RSS 79.1 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       1,507.4 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        6,200.0 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  6,200.0 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   7,758.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  6,198.1 MiB       tracked requested bytes; step 1 in backward; steady 6,199.2 MiB in backward (steps
                                    2-3), -1.1 MiB; startup 6,198.1 MiB in backward; batches during step 1 unknown (no
                                    batch from a DataLoader was seen)
    ACTIVATION    3,096.1 MiB       50% of the peak
    TEMPORARY     1,549.2 MiB       25% of the peak
    INPUT         1,032.0 MiB       17% of the peak
    INTERMEDIATE  520.0 MiB         8% of the peak
    call site     2,080.1 MiB       pad:5849 (torch) <- run:67 <- run:71 <- main:115; ACTIVATION 1,560.1 MiB + INPUT
                                    520.0 MiB; 34% of the peak; from step 1's startup peak
    call site     2,069.4 MiB       ConvolutionBackward0 ← Conv2d._conv_forward:548 (torch) <- run:67 <- run:71 <-
                                    main:115; TEMPORARY 1,549.2 MiB + INTERMEDIATE 520.0 MiB; 33% of the peak
    call site     1,536.0 MiB       Conv2d._conv_forward:548 (torch) <- run:67 <- run:71 <- main:115; ACTIVATION; 25% of
                                    the peak
    call site     512.0 MiB         run:64 <- run:71 <- main:115; INPUT; 8% of the peak
  cuda:0 allocator at peak
                  7,758.0 MiB       reserved; read at the boundary after step 1; allocated 514.3 MiB, active 514.3 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 7,243.7 MiB: 1.7
                                    MiB in split blocks, 7,242.0 MiB other; outside the allocator unavailable (no target
                                    process sample)
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  5,672.9 MiB       tracked requested bytes, not in the step peaks; setup 5,672.9 MiB (until the first
                                    training signal; includes step 1's forward); at its end reading, 1,555.3 MiB of
                                    reserved memory gained while it was open was not allocated (1,555.3 MiB free cache;
                                    reserved 0 MiB -> 5,684.0 MiB, live back to 4,128.7 MiB): held by the allocator, not
                                    by the program; setup's call sites not known (step 1's recorded peak, 6,198.1 MiB,
                                    is not setup's)
  GPU peak baseline
                  built             built at step 2: 88 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 100.0%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `GPU peak 6,200.0 MiB` and `step 1 in backward`: the exact peak and its phase.
- `call site 2,080.1 MiB pad:5849 (torch) <- run:67 ...; ACTIVATION 1,560.1 MiB + INPUT 520.0 MiB;
  34% of the peak`: the largest site is `F.pad`, memory made by the padding and still alive in
  backward.
- `call site 2,069.4 MiB ConvolutionBackward0 ← Conv2d._conv_forward:548`: the convolution's backward
  working on the padded input.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report places the peak in backward and names `pad:5849` (2,080.1 MiB) as its largest site. Memory
allocated by `F.pad` and still alive in backward tells a user that the convolution's padded input is
being saved, which happens only with a non-`'zeros'` `padding_mode`. Switching to `'zeros'`, or
saving the unpadded input and padding again in backward, removes the copies.

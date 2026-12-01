# PyTorch: `Adam(foreach=True)` allocates a parameter-sized temporary in every step

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130, Triton 3.8.0 |
| Upstream report | [pytorch/pytorch#158371](https://github.com/pytorch/pytorch/issues/158371), open feature request; no fix |
| Fix / control | `Adam(fused=True)`, the workaround a maintainer names; same algorithm, same state tensors |
| MemSage status | Reported |

### Summary

On CUDA, `torch.optim.Adam` uses the `foreach` implementation by default. Its step builds temporary
tensor lists, one of them as large as all parameters together. `Adam(fused=True)` runs the same
algorithm in one kernel and allocates nothing beyond the two states. With 1 GiB of parameters the
peak is 5,185.0 MiB with `foreach` against 4,162.0 MiB with `fused`. Nothing is retained: the
temporaries are freed when the step returns.

### Root cause

The issue reports that `foreach=True` allocates "a temporary list the size of all params" during
`optimizer.step()` (in `_multi_tensor_adam`). Making `fused=True` the default is blocked upstream, so
the default path keeps the temporary.

### Reproduction

- The issue has no script. The workload: 16 fp32 `Linear(4096, 4096, bias=False)` layers (1 GiB of
  parameters) trained on a fixed (64, 4096) input for 8 steps.
- Bug: `torch.optim.Adam(lr=1e-4, foreach=True)` (the CUDA default). Control:
  `torch.optim.Adam(lr=1e-4, fused=True)`.
- Both keep the same memory between steps: step 1 creates the two states (2 GiB); no later step keeps
  anything.
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB). Runtime: CPython 3.12.15, torch 2.14.1+cu130,
  triton 3.8.0.

### Measured impact

Without MemSage, identical in every launch:

| | bug (`foreach`) | control (`fused`) |
|---|---|---|
| peak allocated | 5,436,866,560 B (5,185.0 MiB) | 4,364,182,528 B (4,162.0 MiB) |
| peak reserved | 5,208 MiB | 4,184 MiB |
| kept by step 1 | 2,147,483,648 B (two states) | 2,147,491,840 B (states and 16 step tensors) |
| kept by steps 2-8 | 0 | 0 |

The difference, 1,072,684,032 B, is the parameter size (1,073,741,824 B) less 1 MiB of slack in where
each peak falls.

### Limitations

- One synthetic model, one dtype (fp32), one host, one torch version.
- The control is a workaround, not a fixed PyTorch.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported the exact GPU peak, 5,185.0 MiB, in the optimizer step,
and showed the temporary as a call site of its own, `_multi_tensor_adam:790`, 1,024.0 MiB TEMPORARY,
beside the two Adam states. It gives no warning that the peak is too high.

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
memsage · torch · overhead not measured   collector 21.5 ms CPU/s, peak RSS 78.7 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       1,970.0 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        5,185.0 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  5,185.0 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   5,208.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  5,185.0 MiB       tracked requested bytes; step 1 in optimizer; steady 5,185.0 MiB in optimizer (steps
                                    2-3), 0 MiB; startup 5,185.0 MiB in optimizer; batches during step 1 unknown (no
                                    batch from a DataLoader was seen)
    OPTIMIZER_STATE
                  2,048.0 MiB       39% of the peak
    AUTOGRAD      1,056.0 MiB       20% of the peak
    PARAMETER     1,024.0 MiB       20% of the peak
    TEMPORARY     1,024.0 MiB       20% of the peak
    call site     1,056.0 MiB       MmBackward0 ← Linear.forward:134 (torch) <- run:29 <- run:71 <- main:111; AUTOGRAD;
                                    20% of the peak; from step 1's startup peak
    call site     1,024.0 MiB       Adam._init_group:178 (torch) <- run:32 <- run:71 <- main:111; OPTIMIZER_STATE; 20%
                                    of the peak
    call site     1,024.0 MiB       Adam._init_group:182 (torch) <- run:32 <- run:71 <- main:111; OPTIMIZER_STATE; 20%
                                    of the peak
    call site     1,024.0 MiB       run:22 <- run:71 <- main:111; PARAMETER; 20% of the peak
    call site     1,024.0 MiB       _multi_tensor_adam:790 (torch) <- run:32 <- run:71 <- main:111; TEMPORARY; 20% of
                                    the peak
  cuda:0 allocator at peak
                  5,208.0 MiB       reserved; read at the boundary after step 1; allocated 4,161.0 MiB, active 4,161.0
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 1,047.0 MiB:
                                    1.0 MiB in split blocks, 1,046.0 MiB other; outside the allocator unavailable (no
                                    target process sample)
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  1,074.0 MiB       tracked requested bytes, not in the step peaks; setup 1,074.0 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 5,185.0 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 139 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 99.6%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `cuda:0 peak by phase ... step 1 in optimizer`: the peak is inside the optimizer step, not in
  backward.
- `call site 1,024.0 MiB _multi_tensor_adam:790 (torch) <- run:32 ...; TEMPORARY`: a parameter-sized
  temporary allocated inside the multi-tensor (`foreach`) Adam step.
- The two `Adam._init_group:178` / `:182` sites, 1,024.0 MiB OPTIMIZER_STATE each: the two Adam
  states, which the temporary sits beside.
- `NO SUSTAINED GROWTH`: the memory is transient, not retained.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report places the peak inside the optimizer step rather than in backward, and names
`_multi_tensor_adam:790` as a 1,024.0 MiB TEMPORARY site next to the Adam states. A user sees a
parameter-sized temporary in the multi-tensor (`foreach`) Adam path, which leads directly to the
`foreach` implementation as the cause and to `fused=True`, which runs the same algorithm without it.

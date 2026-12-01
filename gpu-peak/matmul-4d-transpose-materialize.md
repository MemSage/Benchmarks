# PyTorch: a broadcast 4D `a @ b.mT` materializes its second operand and its gradient

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130, Triton 3.8.0 (issue reported on 2.10.0) |
| Upstream report | [pytorch/pytorch#173904](https://github.com/pytorch/pytorch/issues/173904), open; no fix |
| Fix / control | `torch.einsum('...ik,...jk', a, b)`, the workaround a PyTorch collaborator gives; the same product |
| MemSage status | Reported |

### Summary

For `a @ b.mT` with a = (1, 32768, 8, 1, 32) and b = (8, 192, 32), `torch.matmul` expands b to
(1, 32768, 8, 32, 192) with stride-0 dimensions and reshapes it to (262144, 32, 192) for one `bmm`,
which copies it: 3 GiB for a 96 KiB operand. In training the backward does the same with the
operand's gradient: a 3 GiB gradient is computed and then summed back to (8, 32, 192). `einsum`
computes the same product as one strided `bmm` and materializes nothing. The training peak is
3,600.4 MiB against 1,136.1 MiB with `einsum`. Nothing is retained.

### Root cause

Traced by a PyTorch collaborator to `_matmul_impl` (`LinearAlgebra.cpp`): the broadcast operand is
expanded and reshaped into a contiguous batch for `bmm`, which forces a copy; the backward produces a
gradient of the expanded shape before reducing it.

### Reproduction

- The report is one forward `a @ b.mT` on fp16 tensors of the shapes above ("it tries to allocate
  3GB"). The workload makes b a trainable fp16 parameter, a a fresh fp16 input each step, loss
  `c.float().square().mean()`, SGD, 8 steps.
- Bug: `c = a @ b.mT`. Control: `c = torch.einsum('...ik,...jk', a, b)`. Results checked equal on a
  slice (at most 2.4e-4 difference in fp16).
- Deviations: a training loop instead of a single forward (with forward only, triage measured a
  3,072 MiB difference, exactly the copy); torch 2.14.1 on an RTX PRO 4500 instead of 2.10.0 on an
  RTX 4090.
- Runtime: CPython 3.12.15, torch 2.14.1+cu130, triton 3.8.0.

### Measured impact

Without MemSage, identical in every launch:

| | bug (`@`) | control (`einsum`) |
|---|---|---|
| peak allocated | 3,775,269,376 B (3,600.4 MiB) | 1,191,281,664 B (1,136.1 MiB) |
| peak reserved | 6,290 MiB | 1,298 MiB |
| allocated after every step | 33,652,736 B | 67,207,168 B |

The difference, 2,583,987,712 B (2,464.3 MiB), is the 3,221,225,472 B materialized gradient less what
the control's own backward holds at its peak.

### Limitations

- One shape, one dtype (fp16), one host, one torch version.
- The control is a workaround, not a fixed PyTorch.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported the exact GPU peak, 3,600.4 MiB, in backward, and named
the materialized gradient as its largest site: `bmm_outer_product`, 3,072.0 MiB (85%). It gives no
warning that the peak is too high.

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
memsage · torch · overhead not measured   collector 21.1 ms CPU/s, peak RSS 79.2 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       1,699.1 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        3,600.4 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  3,600.4 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   6,290.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  3,600.4 MiB       tracked requested bytes; step 1 in backward; steady 3,600.4 MiB in backward (steps
                                    2-3), 0 MiB; startup 3,600.4 MiB in backward; batches during step 1 unknown (no
                                    batch from a DataLoader was seen)
    INTERMEDIATE  3,072.1 MiB       85% of the peak
    TEMPORARY     384.2 MiB         11% of the peak
    ACTIVATION    128.0 MiB         4% of the peak
    call site     3,072.0 MiB       bmm_outer_product:81; INTERMEDIATE; 85% of the peak; from step 1's startup peak
    call site     384.3 MiB         ~ExpandBackward0 ← run:38 <- run:71 <- main:115; TEMPORARY; 11% of the peak
    call site     128.0 MiB         _register_overrides_from_graph.<locals>.eager_router:958 (torch) <-
                                    run.<locals>.op:33 <- run:39; ACTIVATION; 4% of the peak
  cuda:0 allocator at peak
                  6,290.0 MiB       reserved; read at the boundary after step 1; allocated 144.2 MiB, active 144.2 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 6,145.8 MiB: 1.8
                                    MiB in split blocks, 6,144.0 MiB other; outside the allocator unavailable (no target
                                    process sample)
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  3,216.1 MiB       tracked requested bytes, not in the step peaks; setup 3,216.1 MiB (until the first
                                    training signal; includes step 1's forward); at its end reading, 2,881.9 MiB of
                                    reserved memory gained while it was open was not allocated (2,881.9 MiB free cache;
                                    reserved 0 MiB -> 3,218.0 MiB, live back to 336.1 MiB): held by the allocator, not
                                    by the program; setup's call sites not known (step 1's recorded peak, 3,600.4 MiB,
                                    is not setup's)
  GPU peak baseline
                  built             built at step 2: 27 entries in 2 sequences (matched by order); step 1 -> 2 match
                                    confidence 100.0%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `GPU peak 3,600.4 MiB` and `step 1 in backward`: the exact peak and its phase.
- `call site 3,072.0 MiB bmm_outer_product:81; INTERMEDIATE; 85% of the peak`: torch's outer-product
  `bmm` kernel producing the (262144, 32, 192) gradient of the broadcast operand.
- `call site 384.3 MiB ~ExpandBackward0 ← run:38`: the expand's backward that sums that gradient back
  down.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report shows a 3 GiB tensor from a batched `bmm` in backward next to an `ExpandBackward0` that
sums it, for a model whose only parameter is 96 KiB. A gradient thousands of times larger than its
parameter, created by `bmm` and then reduced by an expand's backward, is the signature of a broadcast
operand that was materialized for the batched matmul. That leads to the `a @ b.mT` call and to a
formulation without the broadcast copy, such as `einsum`, which brings the peak to 1,136.1 MiB.

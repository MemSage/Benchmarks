# PyTorch Inductor: with `cpp_wrapper`, unused fallback-kernel outputs live until the call returns

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130 (Inductor), Triton 3.8.0 (issue reported on 2.7.1) |
| Upstream report | [pytorch/pytorch#194602](https://github.com/pytorch/pytorch/issues/194602), open; analysis accepted and marked actionable; no fix PR (checked 2026-11-09) |
| Fix / control | No fix. The control is the report's comparison: the Python wrapper on the same graph |
| MemSage status | Reported |

### Summary

In Inductor's `cpp_wrapper` code generation, every output of a multi-output fallback kernel is bound
to an owning `RAIIAtenTensorHandle`, and an output removed as unused is never reset, so it lives until
the compiled call returns. The Python wrapper drops it at once (`del buf`). Here a compiled forward
runs eight values-only `torch.topk` calls, each with an unused 512 MiB int64 `indices` output; with
the C++ wrapper seven dead `indices` are still alive when the eighth runs. The peak is 6,208.1 MiB
against 2,624.1 MiB with the Python wrapper, a difference of exactly 7 x 512 MiB. Nothing is retained
after the call.

### Root cause

Scheduler dead-code elimination puts an unused output in `V.graph.removed_buffers`, but
`generate_c_shim_fallback_kernel` still binds it to an owning handle, and a removed buffer never gets
a `.reset()`, so it is freed only when `inductor_entry_impl` returns.

### Reproduction

- The report compiles `max_pool3d_with_indices` with an unused `indices` output
  (`mode='reduce-overhead'`). On current torch that op is decomposed and no longer reaches the
  fallback path, so the workload uses the values-only `topk` that the commenter whose analysis the
  reporter accepted uses: eight `torch.topk(h * (1 + 0.01 i), k=width).values` on a (64, 2**20) fp32
  input (values 256 MiB, indices 512 MiB per call), then a trainable `Linear(256, 16)`; MSE loss,
  AdamW, 8 steps.
- Bug: `torch._inductor.config.cpp_wrapper = True`. Control: the Python wrapper. Both in the default
  compile mode; the generated wrappers were checked to call the `topk` fallback 8 times.
- Deviations: `topk` instead of `max_pool3d_with_indices`; default mode instead of `reduce-overhead`;
  a training loop; torch 2.14.1 instead of 2.7.1.
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB). Runtime: CPython 3.12.15.

### Measured impact

Without MemSage, identical in every launch:

| | bug (C++ wrapper) | control (Python wrapper) |
|---|---|---|
| peak allocated | 6,509,614,592 B (6,208.1 MiB) | 2,751,518,208 B (2,624.1 MiB) |
| peak reserved | 6,692 MiB | 2,852 MiB |
| allocated after every step | 67,163,648 B | 67,163,648 B |

The difference is 3,758,096,384 B, exactly seven 536,870,912 B `indices` buffers.

### Limitations

- One op (`topk`, the commenter's substitute), one shape, one host, one torch version; not the
  report's `max_pool3d_with_indices` or `reduce-overhead`.
- The control is the Python wrapper, not a fixed C++ wrapper.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported the exact GPU peak, 6,208.1 MiB, in forward. With a
MemSage development change to GPU site attribution (2026-11-25, later merged), it attributed 5,920.0
MiB (95%) to the compiled call, `compiled call ← Net.forward:60`; the eight `topk` calls are one site.
Without that change, the same build named the line after the `topk` loop, which is wrong. It gives no
warning that the peak is too high.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25, with the development change; and one
launch the same day on the same build without it.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider, with a development change to GPU site attribution applied (later merged as `a11b8256`; not rerun on the merged build) |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch` on the bug program, 2026-11-25, MemSage build `30fe9325` with the site-attribution
change. The text below is the report `memsage run` printed at the end of the launch.

```text
memsage · torch · overhead not measured   collector 15.0 ms CPU/s, peak RSS 78.8 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (reserved changing)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       1,758.0 MiB       highest resident memory of the training process
  /dev/shm        0 MiB             1 files this job maps or holds (1 unlinked, size unknown); mount 0% of 31,175.4 MiB
                                    used

GPU MEMORY
  GPU peak        6,208.1 MiB       highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  allocator peak  6,208.1 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   6,692.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  6,208.1 MiB       tracked requested bytes; step 2 in forward; steady 6,208.1 MiB in forward (steps
                                    2-3), 0 MiB; startup 6,144.0 MiB before the first backward; batches during step 2
                                    unknown (no batch from a DataLoader was seen); usage layer unavailable (baseline not
                                    yet active)
    TEMPORARY     5,632.0 MiB       91% of the peak
    ACTIVATION    288.0 MiB         5% of the peak
    INPUT         256.0 MiB         4% of the peak
    call site     5,920.0 MiB       compiled call ← run.<locals>.Net.forward:60 <- run:74 <- run:71; TEMPORARY 5,632.0
                                    MiB + ACTIVATION 288.0 MiB; 95% of the peak; from B's peak, built from step 2
    call site     256.0 MiB         run:73 <- run:71 <- main:115; INPUT; 4% of the peak
  cuda:0 allocator at peak
                  6,692.0 MiB       reserved; read at the boundary after step 2; allocated 320.1 MiB, active 320.1 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 6,371.9 MiB:
                                    193.9 MiB in split blocks, 6,178.0 MiB other; outside the PyTorch allocator ~326.0
                                    MiB (target-process NVML, sampled 0.1 s later)
  cuda:0 outside the allocator
                  unavailable (reserved changing)
                                    outside the allocator: not judged (reserved changing)
  cuda:0 outside the step
                  256.0 MiB         tracked requested bytes, not in the step peaks; setup 256.0 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 6,144.0 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 658 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 38.9%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch workload.py <same arguments>
```

On the same build without the change (launch of 2026-11-25, `memsage report` on its capture), the
report gave the same peak, phase and categories, and added a host-memory section
(`NO LEAK DETECTED (host memory)`); its call-site line read:

```text
    call site     5,920.0 MiB       forward:64 <- run.<locals>.Net.forward:60 <- run:74; TEMPORARY 5,632.0 MiB +
                                    ACTIVATION 288.0 MiB; 95% of the peak; from B's peak, built from step 2
```

Key lines:

- `GPU peak 6,208.1 MiB` and `step 2 in forward`: the exact peak, in forward, not backward.
- `TEMPORARY 5,632.0 MiB 91% of the peak`: the peak is transient memory inside the forward.
- `call site 5,920.0 MiB compiled call ← run.<locals>.Net.forward:60 ...; 95% of the peak`: the memory
  is held inside one compiled call; the eight `topk` calls are not told apart.
- Without the change, the same 5,920.0 MiB is put at `forward:64`, the `self.head(...)` line after the
  `topk` loop, which is not where it is allocated.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report shows a forward peak almost entirely held inside one compiled call. Memory held by the
compiled call rather than by any tensor the model returns points at buffers kept alive by the
generated wrapper; comparing `cpp_wrapper` on and off isolates the C++ wrapper, and the size
(multiples of 512 MiB) matches the unused `topk` indices. Using the Python wrapper, or not producing
the unused outputs, avoids it.

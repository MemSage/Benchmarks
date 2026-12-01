# PyTorch: under bf16 autocast, compiled `rms_norm` runs in fp32 (2.12+ regression)

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130, Triton 3.8.0 (regression since 2.12) |
| Upstream report | [pytorch/pytorch#188955](https://github.com/pytorch/pytorch/issues/188955), open; regression from [PR #174824](https://github.com/pytorch/pytorch/pull/174824) |
| Fix / control | No fix in any release up to 2.14.1. The control is the workaround the issue names: `torch.autocast(enabled=False)` around the norm |
| MemSage status | Reported |

### Summary

PyTorch PR #174824 put `rms_norm` on autocast's fp32 list, and the policy applies even when the input
and weight are already bf16. Under bf16 autocast the norm's bf16 input is upcast and its output is
fp32; under `torch.compile` the casts become full-size fp32 buffers, so the norm's output and its
gradient are twice the size. In this training step the peak is 2,000.2 MiB against 1,488.2 MiB with
autocast off around the norm: exactly 536,870,912 B (512 MiB), one extra fp32 copy of the
(8, 4096, 4096) activation. On torch 2.11 the two variants are identical. Nothing is retained.

### Root cause

Autocast's fp32 cast policy for `rms_norm` (added by PR #174824, shipped in 2.12) promotes the norm
to fp32 regardless of the input dtype. `rms_norm` already accumulates in fp32 internally, so
disabling autocast around it gives the same math with a bf16 output.

### Reproduction

- The reporter's script: `Linear(4096, 4096, bias=False)` -> `RMSNorm(4096)`, model in bf16,
  `torch.compile`, a bf16 (8, 4096, 4096) input with `requires_grad`, forward under bf16 autocast,
  `out.float().sum().backward()`; plus an AdamW step, 8 iterations with a fresh input each.
- Bug: the norm under the surrounding autocast (returns `torch.float32`). Control: the norm wrapped in
  `torch.autocast(enabled=False)` (returns `torch.bfloat16`).
- Deviations: an AdamW step per iteration; 8 measured iterations instead of 3 warmups and 20 timed;
  torch 2.14.1 on an RTX PRO 4500 instead of 2.12.1 on a B200. The reporter's difference (1.97 vs
  1.47 GiB) is the same 0.5 GiB.
- Runtime: CPython 3.12.15, torch 2.14.1+cu130, triton 3.8.0.

### Measured impact

Without MemSage, identical in every launch:

| | bug | control |
|---|---|---|
| peak allocated | 2,097,325,568 B (2,000.2 MiB) | 1,560,454,656 B (1,488.2 MiB) |
| peak reserved | 2,178 MiB | 1,922 MiB |
| allocated after every step | 167,796,736 B | 167,796,736 B |
| norm output dtype | `torch.float32` | `torch.bfloat16` |

In triage, both variants on torch 2.11.0 peaked at 1,510,385,152 B each (not part of the recorded runs).

### Limitations

- One model, one shape, one host, one torch version; the 2.11 cross-check is from triage only.
- The control is a workaround, not a fixed PyTorch.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported the exact GPU peak, 2,000.2 MiB, in backward, with the
norm's output (`rms_norm`, 512.1 MiB ACTIVATION) and a 512.0 MiB TEMPORARY format copy of its
gradient among the sites at the peak. It states their sizes, not their dtypes, and gives no warning
that the peak is too high.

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
memsage · torch · overhead not measured   collector 18.5 ms CPU/s, peak RSS 78.7 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (reserved changing)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       1,644.6 MiB       highest resident memory of the training process
  /dev/shm        0 MiB             1 files this job maps or holds (1 unlinked, size unknown); mount 0% of 31,175.4 MiB
                                    used

GPU MEMORY
  GPU peak        2,000.2 MiB       highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  allocator peak  2,000.2 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   2,178.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  2,000.2 MiB       tracked requested bytes; step 2 in backward; steady 2,000.2 MiB in backward (steps
                                    2-3), 0 MiB; startup 1,904.1 MiB in backward; batches during step 2 unknown (no
                                    batch from a DataLoader was seen); usage layer unavailable (baseline not yet active)
    TEMPORARY     816.0 MiB         41% of the peak
    ACTIVATION    800.1 MiB         40% of the peak
    INPUT         256.0 MiB         13% of the peak
    OPTIMIZER_STATE
                  64.0 MiB          3% of the peak
    PARAMETER     32.0 MiB          2% of the peak
    AUTOGRAD      32.0 MiB          2% of the peak
    call site     512.1 MiB         rms_norm:3012 (torch) <- forward:39 <- run.<locals>.Net.forward:34 <- run:49;
                                    ACTIVATION; 26% of the peak; from B's peak, built from step 2
    call site     512.0 MiB         coerce_to_expected_memory_format:2527; TEMPORARY; 26% of the peak
    call site     304.0 MiB         rms_norm:3012 (torch) <- forward:39; TEMPORARY; 15% of the peak
    call site     288.0 MiB         forward:35 <- run.<locals>.Net.forward:34 <- run:49; ACTIVATION; 14% of the peak
    call site     256.0 MiB         run:47 <- run:71 <- main:115; INPUT; 13% of the peak
    other sites   128.0 MiB         6% of the peak
  cuda:0 allocator at peak
                  2,178.0 MiB       reserved; read at the boundary after step 2; allocated 1,216.0 MiB, active 1,216.0
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 962.0 MiB:
                                    194.0 MiB in split blocks, 768.0 MiB other; outside the allocator unavailable (no
                                    target process sample)
  cuda:0 outside the allocator
                  unavailable (reserved changing)
                                    outside the allocator: not judged (reserved changing)
  cuda:0 outside the step
                  288.0 MiB         tracked requested bytes, not in the step peaks; setup 288.0 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 1,904.1 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 32 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 76.3%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `GPU peak 2,000.2 MiB` and `step 2 in backward`: the exact peak and its phase.
- `call site 512.1 MiB rms_norm:3012 (torch) <- forward:39 ...; ACTIVATION`: the norm's output, twice
  the 256 MiB a bf16 (8, 4096, 4096) tensor would take.
- `call site 512.0 MiB coerce_to_expected_memory_format:2527; TEMPORARY`: AOT autograd's contiguous
  copy of the gradient, the same fp32 size.
- `call site 304.0 MiB rms_norm:3012 (torch) <- forward:39; TEMPORARY`: more transient memory at the
  same norm.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report places the peak in backward and shows two 512 MiB sites: the norm's output at the compiled
`rms_norm` line and a format copy of its gradient. For a (8, 4096, 4096) activation that is 256 MiB in
bf16, 512 MiB sites mean the norm runs in fp32, which leads a user to autocast's cast policy for
`rms_norm`. Disabling autocast around the norm, as the issue suggests, halves those sites and lowers
the peak by 512 MiB.

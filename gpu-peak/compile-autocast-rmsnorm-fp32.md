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
that the peak is too high. Since memsage-core `main` at `205f66e37`, `memsage preflight --torch`
also warns on the bug program: 512.0 MiB of float32 made by a compiled region under bf16 autocast
was alive at the 2,000.2 MiB peak. The control was not run with `preflight`.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25. `memsage preflight --torch` on
the bug program, one launch, 2026-12-07; see its section below for its build and environment.

| | |
|---|---|
| MemSage build | MemScope analysis and deep provider |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch` on the bug program, one launch, 2026-11-25. The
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

`memsage preflight --torch --seconds 900` on the bug program, one launch, 2026-12-07, with MemSage
built from memsage-core `main` at `205f66e37`, after
[memsage-core#1356](https://github.com/teyon-ai/memsage-core/pull/1356) added the check of float32
tensors made under autocast. It ran in a shared environment (CPython 3.12.8, PyTorch 2.14.1+cu130,
Triton 3.8.0, an NVIDIA RTX PRO 4500 Blackwell), not the case's own runtime. The control was not
run, so false alarms on it were not checked.

```text
preflight: WARN
  Model bound automatically: Net and AdamW (custom loop).
  [warn] GPU memory held only by dead Python references
      512.0 MiB is held only by locals the code does not read again, held through backward of step 2 (this call's peak 2,000.2 MiB, the step's peak):
  out (512.0 MiB)  scenario.py:51 in run, deleted at line 54
    last read or written by sum outside forward, backward and the optimizer step of step 2
  512.0 MiB of it idle across the step's peak; not saved for backward
      Checked over 8 steps, to process exit (3.6 s).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [warn] Float32 tensors made under autocast at the peak
      512.0 MiB of float32 tensors made under a lower-precision autocast was alive at the peak of step 2 on cuda:0 (2,000.2 MiB):
  512.0 MiB float32 made by a compiled region under bfloat16 autocast at scenario.py:48 in run, in forward of step 2
      -> Autocast keeps some operators in float32 on purpose (norms, softmax, losses), and since torch 2.12 `rms_norm` even when its input and weight are already bfloat16 (PyTorch issue #188955). Where the inputs are already in the lower precision and a float32 output is not needed, run the operator outside autocast, `with torch.autocast(device_type, enabled=False):`, or cast its output back; a bfloat16 or float16 output takes half the bytes. A lower point can move the peak to another moment, so the saving is an upper bound.
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 8 (rank 0): libcublas.so.13 16.3 MiB; not growing.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 8 steps, to process exit (3.6 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 8 steps, to process exit (3.6 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (8 in all, 1.12 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
```

Key lines:

- `512.0 MiB float32 made by a compiled region under bfloat16 autocast at scenario.py:48 in run, in
  forward of step 2`: a float32 buffer that `torch.compile`'s code made under the bf16 autocast and
  that was alive at the 2,000.2 MiB peak. It is consistent with the norm's fp32 output: the `run`
  report above names a 512.1 MiB site at the norm's line. Line 48 is the `with torch.autocast` block,
  whose frame the check reads, not the norm's line (39).
- The remedy names autocast's float32 policy for `rms_norm` and the issue's workaround,
  `torch.autocast(enabled=False)` around the operator.
- `out (512.0 MiB) scenario.py:51 in run, deleted at line 54`: the case's own loop keeps the model
  output through backward. The model ends with the norm, so `out` is the norm's float32 output
  (8 × 4096 × 4096 × 4 B = 512 MiB). Both warnings give 512.0 MiB, so they most likely describe
  the same buffer from two sides; the check does not say so, and their savings should not be added.

Under `preflight`, the workload's own "same memory after every step" check fails by 512 B (step 1
against the later steps), a mismatch separate from the 512.0 MiB finding. Earlier runs traced this
difference to MemSage's own device buffers; that cause was not rechecked for this launch.

### How MemSage points to the problem

The report places the peak in backward and shows two 512 MiB sites: the norm's output at the compiled
`rms_norm` line and a format copy of its gradient. For a (8, 4096, 4096) activation that is 256 MiB in
bf16, 512 MiB sites mean the norm runs in fp32, which leads a user to autocast's cast policy for
`rms_norm`. Disabling autocast around the norm, as the issue suggests, halves those sites and lowers
the peak by 512 MiB. `memsage preflight --torch` adds what `run` does not say: 512.0 MiB alive at
the peak is float32 that the compiled region made under bf16 autocast, and it gives that remedy. It
does not name the operator; the `run` report's site at the norm's line does.

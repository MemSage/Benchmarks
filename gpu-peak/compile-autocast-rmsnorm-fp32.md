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
that the peak is too high; the 512 MiB excess shows by comparison with the control.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25. The control was not rerun.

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

- GPU peak 2,000.2 MiB, exact, in backward (step 2).
- `rms_norm` output, 512.1 MiB ACTIVATION, at the compiled norm line.
- A 512.0 MiB TEMPORARY format copy: the fp32 gradient made contiguous by AOT autograd's
  `coerce_to_expected_memory_format`.
- Memory left after each step is flat; no growth.

Rendered excerpt (2026-11-10 record, same peak and site sizes):

```text
NO SUSTAINED GROWTH
No sustained CUDA growth over steps 3-8
  GPU peak        2,000.2 MiB       highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  cuda:0 peak by phase
                  2,000.2 MiB       tracked requested bytes; step 2 in backward; steady 2,000.2 MiB in backward (steps
                                    2-3), 0 MiB; startup 1,904.1 MiB in backward; usage layer unavailable (baseline not
                                    yet active)
    call site       512.1 MiB       forward:39 <- run.<locals>.Net.forward:34 <- run:49; 26% of the peak; from B's peak,
                                    built from step 2
    call site       512.0 MiB       coerce_to_expected_memory_format:2527; 26% of the peak
    call site       304.0 MiB       forward:39; 15% of the peak
    call site       288.0 MiB       forward:35 <- run.<locals>.Net.forward:34 <- run:49; 14% of the peak
    other sites     384.0 MiB       19% of the peak
```

### How MemSage points to the problem

The report places the peak in backward and shows two 512 MiB sites: the norm's output at the compiled `rms_norm` line and a format copy of its gradient. For a (8, 4096, 4096) activation that is 256 MiB in bf16, 512 MiB sites mean the norm runs in fp32, which leads a user to autocast's cast policy for `rms_norm`. Disabling autocast around the norm, as the issue suggests, halves those sites and lowers the peak by 512 MiB.

### Control

Not rerun on 2026-11-25. In the 2026-11-10 record the control's peak equalled its workload's,
1,488.2 MiB, also in backward of step 2, with a 256.1 MiB bf16 norm output and no
`coerce_to_expected_memory_format` site, 3/3 launches. The phase does not separate the variants; the
site sizes do.

### What the report does and does not say

- It gives the exact peak, its phase and the two 512 MiB sites the promotion creates.
- It does not state dtypes: a reader who knows the bf16 activation is 256 MiB can read the 512 MiB
  sites as fp32, but the report does not say so or name autocast. The verdict is about growth
  (`NO SUSTAINED GROWTH`) and names no finding.

### Verification record

| Date | Mode | Launches | Outcome |
|---|---|---|---|
| 2026-11-25 | `memsage run --torch`, bug | 1 | exact peak in backward; 512.1 MiB norm output, 512.0 MiB format copy |
| 2026-11-10 | no MemSage, bug and control | 3 + 3 | 6/6 reproduced, identical bytes |
| 2026-11-10 | `memsage run --torch`, bug | 3 | exact peak in backward 3/3, capture complete |
| 2026-11-10 | `memsage run --torch`, control | 3 | exact peak in backward 3/3, capture complete |

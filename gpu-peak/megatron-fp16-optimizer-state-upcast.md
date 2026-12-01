# Megatron-LM: fp16 Adam moments raise the optimizer step's peak above fp32 moments

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | Megatron-LM `d2b0e35`, TransformerEngine 2.20.2 (`FusedAdam`), PyTorch 2.14.1+cu130 |
| Upstream report | [NVIDIA/Megatron-LM#1477](https://github.com/NVIDIA/Megatron-LM/issues/1477), open (closed by the stale bot, reopened 2025-07-28); a contributor calls the fp32 temporaries expected |
| Fix / control | No fix. The control is the report's own comparison: fp32 moments, otherwise the same flags |
| MemSage status | Reported |

### Summary

With Megatron-LM's precision-aware optimizer and fp16 Adam moments (`--exp-avg-dtype fp16
--exp-avg-sq-dtype fp16`), TransformerEngine's `FusedAdam.step()` upcasts every fp16 moment of the
parameter group to fp32 and keeps all the copies until its multi-tensor kernel has run. The step's
peak is then higher than with fp32 moments, although the fp16 moments are half the size. In the
reproduction the peak is 10,446.5 MiB against 9,136.7 MiB with fp32 moments, 1.143 times, the same
ratio as the report's 56.0 / 49.0 GiB. The copies are freed when the step returns.

### Root cause

In TransformerEngine 2.20.2, `FusedAdam.step()` calls `get_unscaled_state()`, which returns `.float()`
of every fp16 state of the whole parameter group, and keeps the fp32 copies in `unscaled_lists` until
after the multi-tensor kernel. For both moments that is 2 x 4 B per parameter element at once. The
distributed optimizer's shards are per parameter here, so the copy is many allocations that add up to
the report's figure rather than one flat buffer.

### Reproduction

- Megatron-LM's own `pretrain_gpt.py`, 8 iterations on mock data, one process at world size 1 (the
  environment `torchrun --standalone` would set, without the launcher).
- Model: GPT, 8 layers, hidden 2048, 16 heads, SwiGLU FFN 5632, RMSNorm, RoPE, untied embeddings,
  vocabulary 32000, sequence 1024, micro and global batch 1: 542,320,640 parameters. `--bf16
  --use-distributed-optimizer --use-precision-aware-optimizer` (TE `FusedAdam`),
  `--no-gradient-accumulation-fusion`, `--num-workers 0`, `--seed 1234`.
- Bug: `--exp-avg-dtype fp16 --exp-avg-sq-dtype fp16`. Control: fp32 moments (the default).
- Deviations: the report used TE 2.1, torch 2.5.1, Megatron core_r0.10.0 and a larger model.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB); Megatron-LM `d2b0e35`,
  TransformerEngine 2.20.2, torch 2.14.1+cu130, Triton 3.8.0, CPython 3.12.15.

### Measured impact

Measured without MemSage; identical bytes in every launch (3 per variant).

| | Bug (fp16 moments) | Control (fp32 moments) |
|---|---|---|
| Peak allocated | 10,953,982,976 B (10,446.5 MiB) | 9,580,568,064 B (9,136.7 MiB) |
| Peak reserved | 11,093,934,080 B | 9,602,859,008 B |
| Allocated when a steady step starts its optimizer step | 6,615,417,856 B (6,309.0 MiB) | 8,780,420,608 B (8,373.7 MiB) |
| Where the peak is reached | `FusedAdam.step()` of step 2 | forward-backward of step 2 |
| Peak minus steady memory | 4,338,565,120 B = 8 x 542,320,640 | - |

The bug stores 2,169,282,560 B less state and still peaks 1,373,414,912 B (1,309.8 MiB) higher.

### Limitations

- One model (0.54 B parameters, world size 1), one host, one torch and TransformerEngine version.
- No fix exists; the control is a different configuration that stores twice the moment bytes.
- The runs were on a shared machine; launches were serialized by a GPU lock.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` measured the exact peak, 10,446.5 MiB, placed it in the optimizer
step, and named the upcast as its largest call site: `FusedAdam.get_unscaled_state:336`, 4,137.6 MiB
TEMPORARY, exactly 2 x 4 B per moment element. It gives no warning about the peak and does not say
that fp32 moments would avoid it; that shows by comparison with the control (9,136.7 MiB, peaking in
forward).

### How it was run

`memsage run --torch` on the bug, one launch, 2026-11-25, in the case's own environment. An earlier
verification on 2026-11-10 with an older build ran the bug and the control three times each.

| | 2026-11-25 run | 2026-11-10 run |
|---|---|---|
| MemSage build | `30fe9325` (1.0.0, MemScope analysis and deep provider) | `95c86a8d` (1.0.0, MemScope analysis) |
| Python | CPython 3.12.15 | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 | 2.14.1+cu130 |
| Libraries | Megatron-LM `d2b0e35`, TransformerEngine 2.20.2 (built against CUDA 13.0), Triton 3.8.0 | the same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | the same model |

### What MemSage reported on the bug

2026-11-25 (build `30fe9325`): exact peak 10,446.5 MiB in the optimizer step; the upcast,
`FusedAdam.get_unscaled_state:336`, 4,137.6 MiB TEMPORARY.

The 2026-11-10 rendered report (build `95c86a8d`), with the same site:

```text
NO SUSTAINED GROWTH
No sustained CUDA growth over steps 3-8
  GPU peak        10,446.5 MiB      highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  cuda:0 peak by phase
                  10,440.4 MiB      tracked requested bytes; step 2 in optimizer; steady 10,440.4 MiB in optimizer
                                    (steps 2-3), 0 MiB; startup 10,440.4 MiB in optimizer; usage layer unavailable
                                    (baseline not yet active)
    call site     4,137.6 MiB       FusedAdam.get_unscaled_state:336 <- FusedAdam.step:670 <- run.<locals>.step:91; 40%
                                    of the peak; from B's peak, built from step 2
    call site     1,034.4 MiB       FusedAdam._initialize_state:419 <- FusedAdam.initialize_state:466 <-
                                    FusedAdam.step:634; 10% of the peak
    call site     1,034.4 MiB       FusedAdam._initialize_state:421 <- FusedAdam.initialize_state:463 <-
                                    FusedAdam.step:634; 10% of the peak
    call site     1,034.4 MiB       FusedAdam._initialize_state:421 <- FusedAdam.initialize_state:464 <-
                                    FusedAdam.step:634; 10% of the peak
    other sites   3,199.7 MiB       31% of the peak
```

`run.<locals>.step:91` is the reproduction's measuring wrapper around `FusedAdam.step`.

### How MemSage points to the problem

The report places the peak in the optimizer step and names its largest allocation,
`FusedAdam.get_unscaled_state`, 4,137.6 MiB TEMPORARY, next to fp16 moments of about 1 GiB each. A user
sees that the fp16 moments are upcast to fp32 copies of the whole group during the step, so storing
them in fp16 does not lower the peak; the comparison to make is fp32 moments, which the control
shows peak 1,309.8 MiB lower.

### Control

Not rerun on 2026-11-25. On 2026-11-10 (build `95c86a8d`, 3 launches) MemSage reported the control's
peak exactly, 9,136.7 MiB, in step 2's forward (steady 9,125.7 MiB), with the DDP grad buffer and the
two fp32 moments as its largest sites (3 x 2,068.8 MiB). Neither report names a finding; both carry
`NO SUSTAINED GROWTH`.

### What the report does and does not say

- It shows that the peak is inside the optimizer step and that its largest allocation is the 4 GiB
  `get_unscaled_state` temporary, next to 1 GiB fp16 moments.
- It does not say that fp32 moments would lower the peak.
- Here the phase does separate the variants: optimizer for the bug, forward for the control.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-10 | `95c86a8d` | bug and control without MemSage, 3 each | 6/6 reproduced, identical bytes |
| 2026-11-10 | `95c86a8d` | bug under `run --torch` x3 | 3/3 exact peak in optimizer step, all 8 steps captured |
| 2026-11-10 | `95c86a8d` | control under `run --torch` x3 | 3/3 exact peak in forward, all 8 steps captured |
| 2026-11-25 | `30fe9325` | bug under `run --torch` x1 | exact peak in optimizer step; upcast site 4,137.6 MiB |

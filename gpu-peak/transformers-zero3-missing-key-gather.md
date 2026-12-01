# transformers: under ZeRO-3, `from_pretrained` gathers every missing parameter at once

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | transformers 5.22.2, DeepSpeed 0.19.9 (ZeRO-3), PyTorch 2.14.1+cu130 |
| Upstream report | [huggingface/transformers#46822](https://github.com/huggingface/transformers/issues/46822), open; the only fix PR (#46918, chunked gather) was closed unmerged |
| Fix / control | No fix. The control is the shape the maintainer described on the issue: a per-module `GatheredParameters` (`recurse=False`) around each module's own init |
| MemSage status | Reported |

### Summary

When a checkpoint lacks some of the model's parameters, transformers initializes all of them inside a
single ZeRO-3 `GatheredParameters` context, so every missing parameter is all-gathered to full size
on every rank at the same time. The load's peak then grows with the number of missing parameters
instead of with the largest module. In the reproduction the run peaks at 3,716.8 MiB during the load
against 3,192.4 MiB with per-module gathers (the load alone: 3,716.8 vs 2,044.7 MiB). Nothing is
retained after the load.

### Root cause

`_initialize_missing_keys` runs one `initialize_weights()` walk wrapped in a single
`deepspeed.zero.GatheredParameters(<every missing parameter>, modifier_rank=0)`. Under ZeRO-3 that
context all-gathers every listed parameter before the walk starts and releases them only when it
ends. Gathering per module, around each module's own `_initialize_weights` call, bounds the peak by
the largest module.

### Reproduction

- Rank 0 writes a random-weight bf16 checkpoint of a Qwen2-architecture model (hidden 2048,
  intermediate 11008, 16 heads, 2 KV heads, vocabulary 32000, untied head) with 12 decoder layers.
  Both ranks load it under ZeRO-3 into the same architecture with 24 layers (depth up-scaling), so
  layers 12-23, 924,923,904 parameters (1,764.2 MiB in bf16), are missing keys.
- Then `deepspeed.initialize` and 8 optimizer steps of 256 random tokens (torch AdamW, only RMSNorm
  weights train). ZeRO-3 bf16 with scaled-down live-parameter, reuse-distance and bucket sizes.
- Bug: stock transformers 5.22.2. Control: each module's init runs inside a `GatheredParameters` over
  that module's not-yet-initialized `parameters(recurse=False)`. Both initialize the missing weights
  the same way (checked) and give identical losses.
- Deviations: a 2 B Qwen2 model instead of MiniMax-M3 (428B) on 8 B200; 2 NCCL ranks on one GPU
  (NCCL 2.30.7 with `NCCL_MULTI_RANK_GPU_ENABLE=1`), because at world size 1 the gather allocates
  almost nothing; newer torch, DeepSpeed and transformers than the report.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB); transformers 5.22.2, DeepSpeed 0.19.9,
  torch 2.14.1+cu130, Triton 3.8.0, NCCL 2.30.7, CPython 3.12.15.

### Measured impact

Rank 0, measured without MemSage, 3 launches per variant (rank 1 records the same peaks).

| | Bug | Control (per-module gather) |
|---|---|---|
| Run peak allocated | 3,897,367,552 B (3,716.8 MiB) | 3,347,491,840-3,348,540,416 B (3,192.4-3,193.4 MiB) |
| Where | the load | a training step |
| Load peak | 3,897,367,552 B | 2,143,988,736 B (2,044.7 MiB) |
| Allocated after the load | 2,011,868,160 B (1,918.7 MiB) | the same |

The load's peak is 1,753,378,816 B (1,672.1 MiB) higher with one gather. The gather is
1,849,847,808 B, exactly the bf16 bytes of the missing parameters. An earlier run over gloo instead
of NCCL peaked at 3,758.3 MiB for the bug.

### Limitations

- One synthetic model, 2 ranks sharing one GPU (collectives are P2P within the device), one host.
- The control is the maintainer's described shape, written for this reproduction, not a released
  transformers.
- Only rank 0's MemSage capture was examined.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` measured the exact run peak, 3,716.8 MiB, placed it in setup (the
model load, before training), and in setup's breakdown showed the ZeRO-3 all-gather as a site of its
own: `Init._allgather_params_coalesced:2052`, 1,764.2 MiB TEMPORARY, exactly the bf16 size of the
missing parameters, beside the partitioned parameters (`Init._partition_param:1836`, 1,889.2 MiB).
It gives no warning about the peak: the excess is established against the per-module control.

### How it was run

`memsage run --torch` on rank 0 of the bug, one launch, 2026-11-25. An earlier verification on
2026-11-20 ran the bug and control three times each.

| | 2026-11-25 run | 2026-11-20 run |
|---|---|---|
| MemSage build | `30fe9325` (1.0.0, MemScope analysis and deep provider) | `d5dbd788` (1.0.0, MemScope analysis and deep provider) |
| Python | CPython 3.12.15 | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 | 2.14.1+cu130 |
| Libraries | transformers 5.22.2, DeepSpeed 0.19.9, Triton 3.8.0, NCCL 2.30.7 | the same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | the same model |

### What MemSage reported on the bug

2026-11-25 (build `30fe9325`):

| | |
|---|---|
| GPU peak | 3,716.8 MiB, in setup |
| Gather | `Init._allgather_params_coalesced:2052`, 1,764.2 MiB, TEMPORARY |
| Partitions | `Init._partition_param:1836`, 1,889.2 MiB |

It also printed `POTENTIAL MEMORY LEAK DETECTED` for host memory at `Linear.__init__` (model
construction), which is not this bug.

The 2026-11-20 report's GPU rows (build `d5dbd788`; values in bytes):

```text
GPU peak                3,897,367,552   highest allocated bytes observed during recorded step 1
reserved peak           3,963,617,280   allocator-reserved bytes, whole run
cuda:0 peak by phase    3,306,948,681   step 2 in forward; ...; the highest tracked peak was in setup at step 1
cuda:0 outside the step 3,830,769,920   setup 3,653.3 MiB (until the first training signal; includes step 1's forward)
  call site             1,980,921,856   Init._partition_param:1836; ACTIVATION 1,826.6 MiB + INPUT 62.5 MiB; 52% of setup's peak
  call site             1,849,847,808   Init._allgather_params_coalesced:2052 <- Init._all_gather:1757; TEMPORARY; 48% of setup's peak
```

### How MemSage points to the problem

The report shows that the run's peak is not in training but in setup, and that a single TEMPORARY
ZeRO-3 all-gather of 1,764.2 MiB makes it, the full bf16 size of the parameters missing from the
checkpoint. A user sees that one gather covers all of them at once, which points at the single
`GatheredParameters` around `_initialize_missing_keys` and at the fix the maintainer describes:
gather per module.

### Control

Not rerun on 2026-11-25. On 2026-11-20 (build `d5dbd788`, 3 launches) MemSage reported the control's
peak exactly, in a training step (step 2, forward); its largest sites were the partitions
(`_partition_param`, 1,980,821,504 B, 60%) and `LinearFunctionForZeroStage3.forward:92`
(270,532,608 B, 8%), with no large gather site. Neither report names a finding; both carry
`NO SUSTAINED GROWTH`.

### What the report does and does not say

- It shows that the run's peak is in setup, before training, and that 1,764.2 MiB of it is one
  ZeRO-3 all-gather, marked TEMPORARY.
- It does not say that the gather is of the missing parameters, or that it could be done per module.
- The tracked setup row counts requested bytes, 1.71% below the allocator's peak.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-20 | `d5dbd788` | bug and control without MemSage, 3 each | 6/6 reproduced, identical bytes |
| 2026-11-20 | `d5dbd788` | bug under `run --torch` x3 | 3/3 exact peak in setup, gather site named, all 8 steps captured |
| 2026-11-20 | `d5dbd788` | control under `run --torch` x3 | 3/3 exact peak in a training step, all 8 steps captured |
| 2026-11-25 | `30fe9325` | bug under `run --torch` x1 | exact peak in setup; gather site 1,764.2 MiB |

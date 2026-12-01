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
It gives no warning about the peak. It also prints `POTENTIAL MEMORY LEAK DETECTED` for host memory at
`Linear.__init__` (model construction), which is not this bug.

### How it was run

`memsage run --torch` on each of the two ranks of the bug, one launch, 2026-11-25; the report is rank
0's, from `memsage report` on its capture. `memsage preflight` was not run. An earlier verification
on 2026-11-20 (build `d5dbd788`, three launches) gave the same setup peak and gather site.

| | |
|---|---|
| MemSage build | `30fe9325` (1.0.0, MemScope analysis and deep provider) |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | transformers 5.22.2, DeepSpeed 0.19.9, Triton 3.8.0, NCCL 2.30.7 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch` on build `30fe9325`, launched 2026-11-25 (rank 0 of 2); the text is `memsage report --color never <capture>` on that capture (paths shortened).

```text
memsage · torch · rank 0 · <host> · overhead not measured   collector 18.5 ms CPU/s, peak RSS 78.6 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (reserved changing)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       5,709.4 MiB       highest resident memory of the training process
  /dev/shm        0 MiB             1 files this job maps or holds (1 unlinked, size unknown); mount 0% of 31,175.4 MiB
                                    used

GPU MEMORY
  GPU peak        3,716.8 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  3,716.8 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   3,780.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  3,153.8 MiB       tracked requested bytes; step 2 in forward; steady 3,153.8 MiB in forward (steps
                                    2-3), 0 MiB; startup 2,955.0 MiB in backward; batches during step 2 unknown (no
                                    batch from a DataLoader was seen); peak moved 1 times, last backward -> forward at
                                    step 2; the highest tracked peak was in setup at step 1, 3,653.3 MiB, outside the
                                    training step; usage layer unavailable (baseline not yet active)
    ACTIVATION    2,929.7 MiB       93% of the peak
    TEMPORARY     129.0 MiB         4% of the peak
    INPUT         62.5 MiB          2% of the peak
    AUTOGRAD      32.0 MiB          1% of the peak
    call site     1,889.1 MiB       zero_wrapper_for_fp_tensor_constructor.<locals>.wrapped_fn:269 <-
                                    Init._partition_param:1836 <- ; ACTIVATION 1,826.6 MiB + INPUT 62.5 MiB; 60% of the
                                    peak; from B's peak, built from step 2
    call site     258.0 MiB         LinearFunctionForZeroStage3.forward:92 <- zero3_linear_wrap:149 <-
                                    Qwen2MLP.forward:46; ACTIVATION; 8% of the peak
    call site     129.0 MiB         Qwen2MLP.forward:46 <- Qwen2DecoderLayer.forward:288 <-
                                    GradientCheckpointingLayer.__call__:111; ACTIVATION; 4% of the peak
    call site     129.0 MiB         silu:2451 (torch) <- SiLUActivation.forward:103 <- Qwen2MLP.forward:46 <-
                                    Qwen2DecoderLayer.forw; ACTIVATION; 4% of the peak
    call site     125.0 MiB         instrument_w_nvtx.<locals>.wrapped_fn:33 <- AllGatherCoalescedHandle.wait:795 <-
                                    instrument_w_nv; ACTIVATION; 4% of the peak
    other sites   623.7 MiB         20% of the peak
  cuda:0 allocator at peak
                  3,644.0 MiB       reserved; read at the boundary after step 2; allocated 2,079.5 MiB, active 2,079.5
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 1,564.5 MiB:
                                    54.5 MiB in split blocks, 1,510.0 MiB other; outside the PyTorch allocator ~1,620.0
                                    MiB (target-process NVML, sampled 0.5 s earlier)
  cuda:0 outside the allocator
                  unavailable (reserved changing)
                                    outside the allocator: not judged (reserved changing)
  cuda:0 outside the step
                  3,653.3 MiB       tracked requested bytes, not in the step peaks; setup 3,653.3 MiB (until the first
                                    training signal; includes step 1's forward)
    ACTIVATION    1,826.6 MiB       50% of setup's peak
    TEMPORARY     1,764.2 MiB       48% of setup's peak
    INPUT         62.5 MiB          2% of setup's peak
    call site     1,889.2 MiB       zero_wrapper_for_fp_tensor_constructor.<locals>.wrapped_fn:269 <-
                                    Init._partition_param:1836 <- ; ACTIVATION 1,826.6 MiB + INPUT 62.5 MiB; 52% of
                                    setup's peak; from step 1's startup record (setup's peak)
    call site     1,764.2 MiB       Init._allgather_params_coalesced:2052 <- Init._all_gather:1757 <-
                                    instrument_w_nvtx.<locals>.wra; TEMPORARY; 48% of setup's peak
  GPU peak baseline
                  built             built at step 2: 3,637 entries in 7 sequences (matched by order); step 1 -> 2 match
                                    confidence 91.7%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%); baseline partly dynamic: 6 entries, 0.014 MiB

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  ⚠  POTENTIAL MEMORY LEAK DETECTED (3 suspects)                    ║
║     Evidence: potential leak at Linear.__init__ (torch/nn/modules  ║
║               /linear.py:109)                                      ║
╚════════════════════════════════════════════════════════════════════╝
Suspect #1  [GROWING SITE]  Linear.__init__ (torch/nn/modules/linear.py:109)
  Evidence      : potential leak at Linear.__init__ (torch/nn/modules/linear.py:109); in 1 growth
                  window
  Window 1      : 430.0 MiB not freed of 430.0 MiB allocated; 100% of its
                  first-half bytes kept (cut: deadline)
  Native stack  : c10::alloc_cpum in libc10.so <-
                  c10::DefaultCPUAllocator::allocatem in libc10.so <-
                  at::detail::empty_generic(c10::ArrayRef<long>,
                  c10::Allocator*, c10::DispatchKeySet, c10::ScalarType,
                  std::optional<c10::MemoryFormat>) in libtorch_cpu.so <-
                  at::detail::empty_cpu(c10::ArrayRef<long>, c10::ScalarType,
                  bool, std::optional<c10::MemoryFormat>) in libtorch_cpu.so
                  (largest allocation)
Suspect #2  [GROWING SITE]  Linear.__init__ (torch/nn/modules/linear.py:109)
  Evidence      : potential leak at Linear.__init__ (torch/nn/modules/linear.py:109); in 1 growth
                  window
  Window 1      : 344.0 MiB not freed of 344.0 MiB allocated; 100% of its
                  first-half bytes kept (cut: deadline)
  Native stack  : c10::alloc_cpum in libc10.so <-
                  c10::DefaultCPUAllocator::allocatem in libc10.so <-
                  at::detail::empty_generic(c10::ArrayRef<long>,
                  c10::Allocator*, c10::DispatchKeySet, c10::ScalarType,
                  std::optional<c10::MemoryFormat>) in libtorch_cpu.so <-
                  at::detail::empty_cpu(c10::ArrayRef<long>, c10::ScalarType,
                  bool, std::optional<c10::MemoryFormat>) in libtorch_cpu.so
                  (largest allocation)
Suspect #3  [GROWING SITE]  Linear.__init__ (torch/nn/modules/linear.py:109)
  Evidence      : potential leak at Linear.__init__ (torch/nn/modules/linear.py:109); in 1 growth
                  window
  Window 1      : 344.0 MiB not freed of 344.0 MiB allocated; 100% of its
                  first-half bytes kept (cut: deadline)
  Native stack  : c10::alloc_cpum in libc10.so <-
                  c10::DefaultCPUAllocator::allocatem in libc10.so <-
                  at::detail::empty_generic(c10::ArrayRef<long>,
                  c10::Allocator*, c10::DispatchKeySet, c10::ScalarType,
                  std::optional<c10::MemoryFormat>) in libtorch_cpu.so <-
                  at::detail::empty_cpu(c10::ArrayRef<long>, c10::ScalarType,
                  bool, std::optional<c10::MemoryFormat>) in libtorch_cpu.so
                  (largest allocation)
Status: POTENTIAL MEMORY LEAK DETECTED (3 suspects)
```

Key lines:

- `GPU peak        3,716.8 MiB`: the exact run peak.
- `the highest tracked peak was in setup at step 1, 3,653.3 MiB, outside the training step`: the peak is in the model load, not in training (tracked requested bytes, 1.71% below the allocator's peak).
- `call site     1,764.2 MiB       Init._allgather_params_coalesced:2052 <- Init._all_gather:1757`, `TEMPORARY; 48% of setup's peak`: one ZeRO-3 all-gather of the full bf16 size of the missing parameters.
- `call site     1,889.2 MiB       ... Init._partition_param:1836`: the partitioned parameters, which the gather sits beside.
- `POTENTIAL MEMORY LEAK DETECTED (3 suspects)` at `Linear.__init__`: host memory kept by model construction, not this bug.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report shows that the run's peak is not in training but in setup, and that a single TEMPORARY
ZeRO-3 all-gather of 1,764.2 MiB makes it, the full bf16 size of the parameters missing from the
checkpoint. A user sees that one gather covers all of them at once, which points at the single
`GatheredParameters` around `_initialize_missing_keys` and at the fix the maintainer describes:
gather per module.

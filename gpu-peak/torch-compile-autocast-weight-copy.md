# PyTorch: `torch.compile` with bf16 autocast keeps one weight copy per call

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.9.1 (+cu130 pinned; the MemSage run of 2026-11-25 used 2.9.1+cu128), Triton 3.5.1 |
| Upstream report | [pytorch/pytorch#133637](https://github.com/pytorch/pytorch/issues/133637), closed by the reporter on 2025-02-28 without a fix |
| Fix / control | No fix exists. The control is the same calls in eager mode under the same autocast region |
| MemSage status | Reported |

### Summary

Under `torch.autocast` (bf16), an fp32 `nn.Linear` weight is cast to bf16 for the matmul. In eager mode
autocast caches that cast for the whole autocast region, so every call shares one bf16 copy. Under
`torch.compile` the cast is traced into the compiled graph, so every call makes its own bf16 copy, and
when the input requires grad the graph saves that copy for backward. With 64 calls on a 2048 x 2048
weight and all outputs kept alive, the bug holds 64 distinct 8 MiB weight copies instead of one: the
loop grows by 563,085,312 B against 34,607,104 B in eager mode. Nothing fails; the memory is freed
when the graphs are released.

### Root cause

From the generated code quoted in the issue, each compiled forward does:

```python
buf0 = <bf16 copy of the input slice>        # aten._to_copy
buf1 = <bf16 copy of the 2048x2048 weight>   # aten._to_copy, 8 MiB
buf3 = addmm(bias_bf16, buf0, buf1.T)
return (buf3, buf0, buf1)                    # buf0 and buf1 saved for backward
```

AOTAutograd saves `buf1` with `ctx.save_for_backward`, so each call keeps its private copy alive as
long as its output's graph lives. Eager autocast instead reuses its cached cast. The issue reports it
against 2.3.1; it still reproduces with 2.9.1 and 2.13.0.

### Reproduction

- Input `torch.rand(50, 64, 2048)` on CUDA, made to require grad; `nn.Linear(2048, 2048)`; one bf16
  autocast region; one call per slice (64 calls), every output kept; seed 0.
- Bug: the Linear wrapped in `torch.compile`. Control: the same Linear called eagerly.
- Forward only, as in the upstream reproduction; the graphs are held alive and backward is never run.
  A dummy optimizer step on an unused scalar marks three boundaries: after setup, with every call's
  graph alive, and after the outputs are released.
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB). Runtime: CPython 3.12, torch 2.9.1+cu130,
  triton 3.5.1.

### Measured impact

Without MemSage, identical in every launch (torch 2.9.1+cu130):

| | Bug (compiled) | Control (eager) |
|---|---|---|
| first call | +8,798,208 B | +8,802,304 B |
| each later call | +8,798,208 B | +409,600 B |
| loop growth (64 calls) | 563,085,312 B (67.1 weight copies) | 34,607,104 B (4.1 copies) |
| distinct saved bf16 weight copies | 64 | 1 |
| after freeing the outputs | back to 53,617,664 B (pre-loop) | same |

One bf16 copy of the weight is 8,388,608 B. The bug pays it on every call; the control pays it once.

### Limitations

- One shape (2048 x 2048, 64 calls) and one dtype (bf16); the issue reports the same with fp16.
- Forward only. A training loop that runs backward after each call frees the copies; the amplification
  matters when many compiled calls share one graph before backward (loops over time steps or chunks).
- The control is eager mode, not a fixed PyTorch, because no fix exists.
- One host; torch 2.13.0 was checked without MemSage only.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported the exact GPU peak, 588.1 MiB, in forward, with 537.0 MiB
(91%) of it at the line that calls the compiled module, so the per-call weight copies are shown with
their call site, though not told apart from each other. An earlier record under
`memsage preflight training` showed, in its JSON report, exactly 64 INTERMEDIATE tensors of one weight
copy each added at the step with the graphs alive and removed at the next.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider |
| Python | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 (the case pins 2.9.1+cu130; its version check was bypassed) |
| Libraries | not recorded separately for this run |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

Earlier record (2026-10-22): `memsage preflight training` over a 3-step window, MemSage build
`74aaa80a` (1.19.3), CPython 3.12.15, torch 2.9.1+cu130, triton 3.5.1, same GPU model.

### memsage run report

`memsage run --torch` on the bug program, one launch, 2026-11-25, MemSage build `30fe9325`, torch
2.9.1+cu128. The text below is `memsage report` on that capture.

```text
memsage · torch · overhead not measured   collector 29.2 ms CPU/s, peak RSS 82.1 MiB
────────────────────────────────────────────────────────────────────────────
NOT EVALUATED
CUDA growth not evaluated: too few steps for a full window

CPU MEMORY
  host peak       1,401.5 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        588.1 MiB         highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  allocator peak  588.1 MiB         the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   714.0 MiB         allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  587.1 MiB         tracked requested bytes; step 2 in forward; steady 587.1 MiB in forward (steps 2-3),
                                    0 MiB; startup 50.1 MiB before the first backward; batches during step 2 unknown (no
                                    batch from a DataLoader was seen); usage layer unavailable (baseline not yet active)
    ACTIVATION    546.1 MiB         93% of the peak
    INPUT         25.0 MiB          4% of the peak
    PARAMETER     16.0 MiB          3% of the peak
    call site     537.0 MiB         run:150 <- main:228 <- <module>:5; ACTIVATION; 91% of the peak; from B's peak, built
                                    from step 2
    call site     25.0 MiB          run:130 <- main:228 <- <module>:5; INPUT; 4% of the peak
    call site     16.0 MiB          run:132 <- main:228 <- <module>:5; PARAMETER; 3% of the peak
    call site     9.1 MiB           Linear.forward:134 (torch) <- run:140 <- main:228 <- <module>:5; ACTIVATION; 2% of
                                    the peak
  cuda:0 allocator at peak
                  714.0 MiB         reserved; read at the boundary after step 2; allocated 588.1 MiB, active 588.1 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 125.9 MiB: 125.9
                                    MiB in split blocks, 0 MiB other; outside the allocator unavailable (no target
                                    process sample)
  cuda:0 outside the allocator
                  unavailable (no target process sample)
                                    outside the allocator: not judged (no target process sample)
  cuda:0 outside the step
                  58.5 MiB          tracked requested bytes, not in the step peaks; setup 58.5 MiB (until the first
                                    training signal; includes step 1's forward)
    INPUT         25.0 MiB          43% of setup's peak
    PARAMETER     16.0 MiB          27% of setup's peak
    ACTIVATION    9.1 MiB           16% of setup's peak
    TEMPORARY     8.4 MiB           14% of setup's peak
    call site     25.0 MiB          run:130 <- main:228 <- <module>:5; INPUT; 43% of setup's peak; from step 1's startup
                                    record (setup's peak)
    call site     17.5 MiB          Linear.forward:134 (torch) <- run:140 <- main:228 <- <module>:5; ACTIVATION 9.1 MiB
                                    + TEMPORARY 8.4 MiB; 30% of setup's peak
    call site     16.0 MiB          run:132 <- main:228 <- <module>:5; PARAMETER; 27% of setup's peak
  GPU peak baseline
                  built             built at step 2: 1,183 entries in 1 sequences (matched by order); step 1 -> 2 match
                                    confidence 0.0%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%); baseline partly dynamic: 1,176 entries, 3,152.6 MiB

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  ⚠  POTENTIAL MEMORY LEAK DETECTED (3 suspects)                    ║
║     Evidence: potential leak at Linear.forward                     ║
║               (torch/nn/modules/linear.py:134) (allocated without  ║
║               the GIL, sampled)                                    ║
╚════════════════════════════════════════════════════════════════════╝
  Scope         : windows record joined processes; 7 forked processes not
                  checked
Suspect #1  [GROWING SITE]  Linear.forward (torch/nn/modules/linear.py:134) (allocated without the GIL, sampled)
  Evidence      : potential leak at Linear.forward
                  (torch/nn/modules/linear.py:134) (allocated without the GIL,
                  sampled); in 1 growth window
  Window 1      : about 123.8 MiB not freed of about 123.8 MiB allocated,
                  estimated from 65 samples; 100% of its first-half bytes kept
                  (cut: deadline)
  Native stack  : libcuda.so.595.99.02+0x29957f <- libcuda.so.595.99.02+0x260fb5
                  <- libcuda.so.595.99.02+0x2bfe8b <-
                  libcuda.so.595.99.02+0x2c0c76 (11 of 14 unwound samples)
  Native stack  : libcuda.so.595.99.02+0x25e202 <- libcuda.so.595.99.02+0x2bfdec
                  <- libcuda.so.595.99.02+0x2c0c76 <-
                  libcuda.so.595.99.02+0x3244e2 (1 of 14 unwound samples)
  Native stack  : libcublasLt.so.12+0x7f5d2ec <- libcublasLt.so.12+0x193e0d7 <-
                  libcublasLt.so.12+0x193e389 <- libcublasLt.so.12+0x1d923db (1
                  of 14 unwound samples)
  Native stack  : libcuda.so.595.99.02+0x4d0326 <- libcuda.so.595.99.02+0x4a4753
                  <- libcuda.so.595.99.02+0x4c335c <-
                  libcuda.so.595.99.02+0x2991d6 (1 of 14 unwound samples)
Suspect #2  [GROWING SITE]  run (workload.py:147) (allocated without the GIL, sampled)
  Evidence      : potential leak at run (workload.py:147) (allocated without the
                  GIL, sampled); in 1 growth window
  Window 1      : about 28.9 MiB not freed of about 28.9 MiB allocated,
                  estimated from 59 samples; 100% of its first-half bytes kept
                  (cut: deadline)
  Native stack  : libcuda.so.595.99.02+0x29957f <- libcuda.so.595.99.02+0x260fb5
                  <- libcuda.so.595.99.02+0x2bfe8b <-
                  libcuda.so.595.99.02+0x2c0c76 (16 of 19 unwound samples)
  Native stack  : libcuda.so.595.99.02+0x4d0326 <- libcuda.so.595.99.02+0x4b2419
                  <- libcuda.so.595.99.02+0x4c30ec <-
                  libcuda.so.595.99.02+0x2991d6 (1 of 19 unwound samples)
  Native stack  : libcuda.so.595.99.02+0x25e202 <- libcuda.so.595.99.02+0x2bfdec
                  <- libcuda.so.595.99.02+0x2c0c76 <-
                  libcuda.so.595.99.02+0x3244e2 (1 of 19 unwound samples)
  Native stack  : libcuda.so.595.99.02+0x3d8912 <- libcuda.so.595.99.02+0x3da384
                  <- libcuda.so.595.99.02+0x119d2eb <-
                  libcuda.so.595.99.02+0x252204 (1 of 19 unwound samples)
Suspect #3  [GROWING SITE]  updatecache (linecache.py:139)
  Evidence      : potential leak at updatecache (linecache.py:139); in 1 growth
                  window
  Window 1      : 1.1 MiB not freed of 1.9 MiB allocated; 61% of its first-half
                  bytes kept (cut: deadline)
  Native stack  : dynamo__custom_eval_frame in libtorch_python.so (9 of 9
                  unwound samples)
Status: POTENTIAL MEMORY LEAK DETECTED (3 suspects)
```

Key lines:

- `GPU peak 588.1 MiB` and `step 2 in forward`: the exact peak, in forward, with the outputs of 64
  compiled calls alive.
- `call site 537.0 MiB run:150 <- main:228 ...; ACTIVATION; 91% of the peak`: almost all of the peak
  is at the line that calls the compiled module; the 64 copies are one site, not told apart.
- `call site 16.0 MiB run:132 ...; PARAMETER`: the fp32 weight itself, for scale.
- The `POTENTIAL MEMORY LEAK DETECTED` section is about host memory at `Linear.forward`, the workload
  and `linecache`; it is not this bug.

### memsage preflight report

`memsage preflight training --steps 3` on the bug program, 2026-10-22, MemSage build `74aaa80a`
(1.19.3), torch 2.9.1+cu130; one of 3 launches, which gave identical increments. Only the JSON report
was kept; below, from `memsage preflight report --json` (as pruned into the case's fixtures),
trimmed. The increment vectors are indexed by MemSage's categories in the order UNKNOWN, PARAMETER,
OPTIMIZER_STATE, INPUT, TEMPORARY, ACTIVATION, GRADIENT, AUTOGRAD_DETAIL, INTERMEDIATE, PREEXISTING,
BUFFER.

```json
{
  "verdict": "pass",
  "training_gpu": {
    "processes": [
      {
        "status": "measured",
        "report": {
          "badge": "UNAVAILABLE",
          "finding": "This capture ran a fixed step window, which reaches no verdict",
          "format": "memsage-training-report",
          "qualifier": "no verdict for a fixed --steps window",
          "status": "unavailable",
          "version": 1
        },
        "analysis_window": {
          "last_step": 3,
          "mode": "complete",
          "reason": null,
          "segments": 1,
          "threads_remapped": false
        },
        "devices": [
          {
            "device_index": 0,
            "peak_bytes": 615657480,
            "final_bytes": 52568072
          }
        ],
        "analysis": {
          "analysis": {
            "increments": [
              {
                "step": 2,
                "bytes": [9568264, 16785412, 0, 0, 0, 39321600, 0, 0, 549978112, 0, 0],
                "delta": [0, 0, 0, 0, 0, 13107200, 0, 0, 549978112, 0, 0],
                "changes": [
                  [], [], [], [], [],
                  [
                    {"added": true, "tensor": {"allocation_id": 955, "bytes": 204800, "category": 5, "tensor_id": 934, "version": 1}},
                    "[... 63 more ...]"
                  ],
                  [], [],
                  [
                    {"added": true, "tensor": {"allocation_id": 949, "bytes": 8388608, "category": 8, "tensor_id": 928, "version": 0}},
                    "[... 127 more ...]"
                  ],
                  [], []
                ]
              },
              {
                "step": 3,
                "bytes": [9568264, 16785412, 0, 0, 0, 26214400, 0, 0, 0, 0, 0],
                "delta": [0, 0, 0, 0, 0, -13107200, 0, 0, -549978112, 0, 0],
                "changes": "[...]"
              }
            ]
          }
        }
      }
    ]
  }
}
```

Key lines:

- Step 2 `delta` index 8 (INTERMEDIATE), `549978112` B: 64 x 8,388,608 B (one bf16 copy of the 2048 x
  2048 weight per compiled call) plus 64 x 204,800 B; the `changes` list holds 64 added INTERMEDIATE
  tensors of exactly 8,388,608 B, each its own allocation.
- Step 3 `delta` index 8, `-549978112` B: the same tensors removed when the outputs are released.
- `"badge": "UNAVAILABLE"`, `"qualifier": "no verdict for a fixed --steps window"`: the rendered report
  named no finding; the copies are visible only in the JSON increments.

### How MemSage points to the problem

The run report puts 91% of the forward peak on the one line that calls the compiled module. A user is
led to the compiled call as the holder of per-call memory; in the earlier `preflight training` record
the JSON step increment made it concrete as 64 INTERMEDIATE tensors of exactly one weight copy
(8,388,608 B) each, added while the outputs are alive and removed when they are released. From there
the user can recognise per-call bf16 weight casts saved for backward; running eager, where autocast
shares one copy, or keeping the module in bf16 is the way out.

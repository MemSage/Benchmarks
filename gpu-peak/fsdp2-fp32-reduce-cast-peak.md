# PyTorch FSDP2: an fp32 reduce of a bf16 embedding gradient raises the backward peak

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130 (FSDP2, `fully_shard`), Triton 3.8.0, NCCL 2.30.7 |
| Upstream report | [pytorch/pytorch#158698](https://github.com/pytorch/pytorch/issues/158698), open enhancement (2025-07-19); no numbers, no script, no fix |
| Fix / control | The workaround given on the issue: `fully_shard` the embedding separately with `reduce_dtype=bf16` |
| MemSage status | Reported |

### Summary

With `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)` and bf16-stored parameters, FSDP2's
`foreach_reduce` copies the dense `nn.Embedding` gradient into an fp32 reduce-scatter input,
reduce-scatters it into an fp32 output, and only then casts the output to bf16 in a new allocation.
For a large-vocabulary embedding, the last layer to be reduced, the fp32 buffers are twice the bf16
gradient. On two ranks the peak is 2,656.0 MiB against 1,632.0 MiB with the embedding reduced in bf16.
Nothing is retained after the step.

### Root cause

In `torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py` (2.14.1), the reduce-scatter input and
output are allocated in `reduce_dtype`, and the bf16 result comes from `_to_dtype_if_needed` (line 696),
a separate allocation. Fusing the reduce, division and cast is not implemented in 2.14.1.

### Reproduction

- The issue has no model. The workload is a stand-in for a language model's first layer, in bf16:
  `Embedding(131072, 2048)` (512 MiB), four `Linear(2048, 2048, bias=False)` with ReLU, a
  `Linear(2048, 1)` head; token ids (8, 512) per rank; `float().mean()` loss; SGD, 8 steps. The
  embedding, each Linear and the root are separate `fully_shard` groups.
- Bug: the embedding reduces in fp32 like every other group. Control: only the embedding's reduce
  dtype changed to bf16.
- Two ranks under torchrun, both on one GPU over NCCL (`NCCL_MULTI_RANK_GPU_ENABLE=1`, NCCL 2.30.7),
  not two GPUs; FSDP2's buffers do not depend on the transport.
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB). Runtime: CPython 3.12.15.

### Measured impact

Without MemSage, identical in every launch, on both ranks:

| | bug (fp32 reduce) | control (bf16 reduce for the embedding) |
|---|---|---|
| peak allocated (rank 0 and rank 1) | 2,785,059,840 B (2,656.0 MiB) | 1,711,318,016 B (1,632.0 MiB) |
| peak reserved (rank 0) | 4,218 MiB | 2,682 MiB |
| allocated before step 1 / steps 2-8 | 285,249,536 B / 352,358,400 B | same |

The difference is 1,073,741,824 B (1,024.0 MiB), twice the bf16 embedding gradient: 768 MiB more in
FSDP's reduce buffers (1,536 vs 768 MiB) and the 272 MiB bf16 cast, less 16 MiB in other sites.

### Limitations

- The issue gives no model or numbers; the model is a stand-in.
- Two ranks share one GPU, so collectives run over NCCL's intra-device transport.
- The control is a workaround, not a fixed PyTorch.
- One host, one torch version, one NCCL version.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported rank 0's exact GPU peak, 2,656.0 MiB, in backward, and
showed the separate bf16 cast the issue points at as a site of its own, `_to_dtype_if_needed:177`,
272.0 MiB, beside FSDP's reduce buffers. It gives no warning that the peak is too high.

`memsage preflight --torch --steps 8` (2026-12-04) reports the same peak and site, `_to_dtype_if_needed:177`, 272.0 MiB, and sees no GPU growth over the 8 steps; like `run`, it gives no finding about the peak. Its one warning, that both ranks share one GPU, is the case's setup, not this bug.

### How it was run

One launch on 2026-11-25: two torchrun ranks, each under its own `memsage run --torch`; the report is
rank 0's.

| | |
|---|---|
| MemSage build | MemScope analysis and deep provider |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0, NCCL 2.30.7 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch`, bug program, 2026-11-25. The text below is
`memsage report` on rank 0's capture.

```text
memsage · torch · rank 0 · <host> · overhead not measured   collector 19.6 ms CPU/s, peak RSS 78.9 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       2,981.6 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        2,656.0 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  2,656.0 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   4,218.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  2,656.0 MiB       tracked requested bytes; step 1 in backward; steady 2,656.0 MiB in backward (steps
                                    2-3), 0 MiB; startup 2,656.0 MiB in backward; batches during step 1 unknown (no
                                    batch from a DataLoader was seen)
    TEMPORARY     2,048.0 MiB       77% of the peak
    AUTOGRAD      304.0 MiB         11% of the peak
    INPUT         256.0 MiB         10% of the peak
    ACTIVATION    48.0 MiB          2% of the peak
    call site     1,536.0 MiB       DefaultAllocMixin.allocate:59; TEMPORARY; 58% of the peak; from step 1's startup
                                    peak
    call site     512.0 MiB         EmbeddingBackward0 ← split_with_sizes_copy:298 (torch) <-
                                    Model.build.<locals>.LanguageModelStem; TEMPORARY; 19% of the peak
    call site     272.0 MiB         _to_dtype_if_needed:177; AUTOGRAD; 10% of the peak
    call site     256.0 MiB         FSDPParam._init_sharded_param:340 (torch) <- run:64 <- run:71 <- main:115; INPUT;
                                    10% of the peak
    call site     32.0 MiB          Linear.forward:134 (torch) <- Model.build.<locals>.LanguageModelStem.forward:41 <-
                                    run:79 <- run; ACTIVATION; 1% of the peak
    other sites   48.0 MiB          2% of the peak
  cuda:0 allocator at peak
                  4,218.0 MiB       reserved; read at the boundary after step 1; allocated 608.0 MiB, active 608.0 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 3,610.0 MiB:
                                    500.0 MiB in split blocks, 3,110.0 MiB other; outside the allocator unavailable (no
                                    target process sample)
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  1,312.0 MiB       tracked requested bytes, not in the step peaks; setup 1,312.0 MiB (until the first
                                    training signal; includes step 1's forward); at its end reading, 976.0 MiB of
                                    reserved memory gained while it was open was not allocated (976.0 MiB free cache;
                                    reserved 0 MiB -> 1,360.0 MiB, live back to 384.0 MiB): held by the allocator, not
                                    by the program; setup's call sites not known (step 1's recorded peak, 2,656.0 MiB,
                                    is not setup's)
  GPU peak baseline
                  built             built at step 2: 118 entries in 5 sequences (matched by order); step 1 -> 2 match
                                    confidence 98.2%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `GPU peak 2,656.0 MiB` and `step 1 in backward`: the exact peak and its phase.
- `call site 1,536.0 MiB DefaultAllocMixin.allocate:59; TEMPORARY`: FSDP's fp32 reduce-scatter input
  and output, three times the 512 MiB bf16 embedding gradient.
- `call site 272.0 MiB _to_dtype_if_needed:177`: the separate cast of the fp32 reduce output back to
  bf16.
- `call site 512.0 MiB EmbeddingBackward0 ...`: the embedding gradient itself.

### memsage preflight report

`memsage preflight --torch --steps 8`, bug program, 2026-12-04, two torchrun ranks; the report below is rank 0's (rank 1's is the same). Earlier MemSage builds could not analyse an FSDP2 rank in this mode: FSDP2's parameters are DTensors, which the capture now reads through their local shard.

| | |
|---|---|
| MemSage build | MemScope analysis and deep provider, built with CUDA 13.0 |
| Python | CPython 3.12.8 |
| PyTorch | 2.14.1+cu130 |
| Libraries | NCCL 2.30.7 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.112.07 |

```text
preflight: WARN
  Model bound automatically: FSDPLanguageModelStem and SGD (custom loop).
  [warn] Ranks sharing one GPU
      GPU cuda:0 (GPU-…) is used by 2 ranks on one host: rank 0 holds 4.1 GiB, and rank 1 holds 4.1 GiB on it too (PyTorch reserved memory, the largest at a sample).
      Checked over 8 steps (2.9 s).
      -> Each rank should keep its memory on its own GPU: call torch.cuda.set_device(local_rank) before any CUDA work, and load models with device_map={"": local_rank} or without device_map.
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 8, per rank (ranks 0-1): NCCL 1.1 GiB, libcublas.so.13 16.3 MiB; not growing.
      Where it was allocated:
        NCCL 640.0 MiB in 64 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:228) <- p2pRecvProxySetup (transport/p2p.cc:724) <- proxyProgressAsync (proxy.cc:1587)
        NCCL 384.0 MiB in 192 allocations at initChannel (channel.cc:44, 48, 60) <- setupChannel (init.cc:793) <- initTransportsRank (init.cc:1555)
        NCCL 128.0 MiB in 64 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:228) <- p2pSendProxySetup (transport/p2p.cc:707) <- proxyProgressAsync (proxy.cc:1587)
        NCCL 4.0 MiB in 2 allocations at devCommSetup (init.cc:587, 589) <- initTransportsRank (init.cc:1690) <- ncclCommInitRankFunc (init.cc:1921)
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 8 steps (3.0 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
      note: rank 0: 128 VMM imported objects stayed open over the window on cuda:0 (long-lived sharing keeps its handles)
      note: rank 1: 128 VMM imported objects stayed open over the window on cuda:0 (long-lived sharing keeps its handles)
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 8 steps (3.0 s).
      note: MemSage ran a garbage collection at every step boundary of the window (16 in all, 0.69 s per process); those steps ran with this memory freed
  [skip] 2 checks not decided (why: --json): Redundant copies under sharding; Parameters the optimizer never changed


memsage · torch preflight · snapshot · rank 0 · <host> · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

IMPACT
  GPU growth      none seen         8 steps watched

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      2,656.0 MiB       tracked peak 2,656.0 MiB at step 1 in backward; this run's FSDP2 policy: param_dtype
                                    bfloat16, reduce_dtype float32, mesh 2; by category below, from step 1's startup
                                    peak; the peak is the highest bytes at an analysed point on this device; devices are
                                    never summed
    TEMPORARY     2,048.0 MiB       77% of the tracked peak
    AUTOGRAD      304.0 MiB         11% of the tracked peak
    INPUT         256.0 MiB         10% of the tracked peak
    ACTIVATION    48.0 MiB          2% of the tracked peak
    call site     1,536.0 MiB       DefaultAllocMixin.allocate:59; TEMPORARY; 58% of the tracked peak; from step 1's
                                    startup peak
    call site     512.0 MiB         EmbeddingBackward0 ← split_with_sizes_copy:298 (torch) <-
                                    Model.build.<locals>.LanguageModelStem; TEMPORARY; 19% of the tracked peak
    call site     272.0 MiB         _to_dtype_if_needed:177; AUTOGRAD; 10% of the tracked peak
    call site     256.0 MiB         FSDPParam._init_sharded_param:340 (torch) <- run:64 <- run:71 <- main:115; INPUT;
                                    10% of the tracked peak
    call site     32.0 MiB          MmBackward0 ← Linear.forward:134 (torch) <-
                                    Model.build.<locals>.LanguageModelStem.forward:42 <-; AUTOGRAD; 1% of the tracked
                                    peak
    call site     32.0 MiB          Linear.forward:134 (torch) <- Model.build.<locals>.LanguageModelStem.forward:41 <-
                                    run:79 <- run; ACTIVATION; 1% of the tracked peak
  cuda:0 outside the step
                  1,312.0 MiB       tracked requested bytes, not in the step peaks; setup 1,312.0 MiB (until the first
                                    training signal; includes step 1's forward); at its end reading, 976.0 MiB of
                                    reserved memory gained while it was open was not allocated (976.0 MiB free cache;
                                    reserved 0 MiB -> 1,360.0 MiB, live back to 384.0 MiB): held by the allocator, not
                                    by the program; setup's call sites not known (step 1's recorded peak, 2,656.0 MiB,
                                    is not setup's)
  optimizer       SGD foreach (inferred)
                                    configuration, not what executed
  FSDP2 policy    param_dtype bfloat16, reduce_dtype float32, mesh 2
                                    6 units

EVIDENCE  observed
  allocation site step 1 · no Python frame, allocated by aten::_to_copy
                  272.0 MiB (partial: partial from arming)
                                    6 blocks, most often 4.0 MiB (4 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  4 more recorded entries with --verbose

NEXT
  → HTML report
    memsage report <capture> --html report.html
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>
```

Key lines:

- `GPU growth none seen 8 steps watched`: the growth check ran over the whole window and found none.
- `GPU 0 peak 2,656.0 MiB` at step 1 in backward, the same peak `run` reports.
- `call site 272.0 MiB _to_dtype_if_needed:177`: the separate bf16 cast.
- `[warn] Ranks sharing one GPU`: the case puts both ranks on one GPU on purpose.

### How MemSage points to the problem

The report shows FSDP's reduce buffers at three times the 512 MiB embedding gradient, plus a 272 MiB
`_to_dtype_if_needed` cast, dominating the backward peak. Reduce buffers larger than the bf16 gradient
and a separate dtype cast after the reduce tell a user that the gradient is being reduced in a wider
dtype than it is stored in. That leads to the `reduce_dtype=fp32` policy on the embedding's group;
reducing that group in bf16 halves the buffers, removes the cast and lowers the peak to 1,632.0 MiB.

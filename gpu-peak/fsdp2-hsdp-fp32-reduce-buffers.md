# PyTorch FSDP2: an HSDP mesh keeps every layer's fp32 reduce buffer until backward ends

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130 (FSDP2, `fully_shard`), Triton 3.8.0, NCCL 2.30.7 |
| Upstream report | [pytorch/pytorch#179128](https://github.com/pytorch/pytorch/issues/179128), open; [PR #179129](https://github.com/pytorch/pytorch/pull/179129) closed unmerged |
| Fix / control | No fix; in 2.14.1 the hold is documented as deliberate. The control is the 1-D mesh the issue compares with |
| MemSage status | Reported |

### Summary

With a 2-D HSDP mesh (even with a replicate dimension of 1) and
`MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`, every `FSDPParamGroup` keeps its layer's
fp32 reduce-scatter output until `finalize_backward`, so by the end of backward one fp32 gradient
shard per layer is alive besides the bf16 gradients. On a 1-D mesh each fp32 buffer is freed right
after its bf16 cast. With 32 layers on two ranks the peak is 2,208.3 MiB against 1,232.5 MiB; the
difference matches the issue (1.78 GB vs 0.76 GB of overhead). Nothing is retained after the step.

### Root cause

In `_fsdp_collectives.py` (2.14.1), `foreach_reduce()` on an HSDP mesh all-reduces the fp32
`reduce_output` and keeps it as `all_reduce_input` (lines 663-671); the bf16 cast at line 696 rebinds
`reduce_output`, but the fp32 buffer stays referenced. `FSDPParamGroup.post_backward` stores it in
`self._all_reduce_state` (`_fsdp_param_group.py` line 785), which only `finalize_backward` clears.
`HSDPMeshInfo` is used for any 2-D mesh, even with a replicate dimension of 1. Upstream keeps the
hold on purpose so the next layer's reduce-scatter cannot reuse the block while this layer's
all-reduce is in flight (PR #140044, regression test PR #180900).

### Reproduction

- The issue's model: 32 bf16 `Linear(4096, 4096, bias=False)` layers, fully sharded per layer and on
  the root, the same mixed-precision policy, a (2, 16, 4096) bf16 input with `sum()` loss; run for
  8 SGD steps.
- Bug: `init_device_mesh("cuda", (1, 2), mesh_dim_names=("replicate", "shard"))`. Control:
  `init_device_mesh("cuda", (2,))`.
- Each rank holds a 32 MiB fp32 shard of each layer's gradient, 1 GiB over 32 layers.
- Two ranks under torchrun on one GPU over NCCL (`NCCL_MULTI_RANK_GPU_ENABLE=1`, NCCL 2.30.7), not
  two GPUs as in the issue; an SGD loop around the issue's single forward and backward.
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB). Runtime: CPython 3.12.15.

### Measured impact

Without MemSage, identical in every launch, on both ranks:

| | bug (HSDP (1, 2)) | control (1-D) |
|---|---|---|
| peak allocated (rank 0 and rank 1) | 2,315,518,976 B (2,208.3 MiB) | 1,292,370,944 B (1,232.5 MiB) |
| peak reserved (rank 0) | 2,714 MiB | 1,722 MiB |
| allocated before step 1 / steps 2-8 | 537,133,056 B / 604,241,920 B | same |

The difference, 1,023,148,032 B (975.8 MiB), is 31 fp32 shards of 32 MiB (992 MiB) less 16 MiB of
slack in where each peak falls.

### Limitations

- Two ranks on one GPU: collectives run inside one device, so their timing differs from the issue's.
- The control is the 1-D mesh, not a fixed PyTorch: the fix PR was closed and 2.14.1 keeps the hold
  on purpose.
- One host, one torch version.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch --steps 8` (2026-12-05) warns on both ranks that GPU memory
stayed allocated across the backward peak after its last observed use: 992.0 MiB in 31 storages of
32 MiB, each last used (as far as MemSage observed) by `aten::to` in backward and released at the end of backward by a callback, not by
autograd. The same finding repeats at the peak of every step from 2 to 8, on both ranks. On the 1-D
mesh (the control, run the same way) that check passes. The report does not say what the storages
are or what holds them. Read with `run`'s report, which attributes 992.0 MiB (31 layers x 32 MiB) to
FSDP's reduce-buffer allocator, they are most likely the layers' fp32 reduce outputs, which FSDP's
all-reduce state keeps (Part 1).

`memsage run --torch` reported rank 0's exact GPU peak, 2,208.3 MiB, in backward, and attributed the
held buffers to FSDP's reduce-buffer allocator, `DefaultAllocMixin.allocate:59`: 992.0 MiB
INTERMEDIATE (31 layers x 32 MiB) plus 96.0 MiB TEMPORARY. It gives no warning that the peak is too
high.

`preflight`'s two other warnings are not this bug: both ranks share one GPU (the case's setup), and the
size-1 replicate dimension creates a one-rank NCCL communicator that holds 388.0 MiB on each rank. That
check also reports its coverage as incomplete (three parts not checked, listed in the report).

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
memsage · torch · rank 0 · <host> · overhead not measured   collector 17.9 ms CPU/s, peak RSS 78.6 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       1,996.9 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        2,208.3 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  2,208.3 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   2,714.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  2,208.3 MiB       tracked requested bytes; step 1 in backward; steady 2,208.3 MiB in backward (steps
                                    2-3), 0 MiB; startup 2,208.3 MiB in backward; batches during step 1 unknown (no
                                    batch from a DataLoader was seen)
    INTERMEDIATE  992.0 MiB         45% of the peak
    AUTOGRAD      544.0 MiB         25% of the peak
    ACTIVATION    528.3 MiB         24% of the peak
    TEMPORARY     128.0 MiB         6% of the peak
    call site     1,088.0 MiB       DefaultAllocMixin.allocate:59; INTERMEDIATE 992.0 MiB + TEMPORARY 96.0 MiB; 49% of
                                    the peak; from step 1's startup peak
    call site     512.0 MiB         FSDPParam._init_sharded_param:340 (torch) <- run:41 <- run:71 <- main:115;
                                    ACTIVATION; 23% of the peak
    call site     512.0 MiB         _to_dtype_if_needed:177; AUTOGRAD; 23% of the peak
    call site     64.0 MiB          MmBackward0 ← Linear.forward:134 (torch) <- run:53 <- run:71 <- main:115; AUTOGRAD
                                    32.0 MiB + TEMPORARY 32.0 MiB; 3% of the peak
    call site     32.0 MiB          Linear.forward:134 (torch) <- run:53 <- run:71 <- main:115; ACTIVATION; 1% of the
                                    peak
  cuda:0 allocator at peak
                  2,714.0 MiB       reserved; read at the boundary after step 1; allocated 1,088.2 MiB, active 1,088.2
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 1,625.8 MiB:
                                    17.8 MiB in split blocks, 1,608.0 MiB other; outside the allocator unavailable (no
                                    target process sample)
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  1,040.0 MiB       tracked requested bytes, not in the step peaks; setup 1,040.0 MiB (until the first
                                    training signal; includes step 1's forward); at its end reading, 562.0 MiB of
                                    reserved memory gained while it was open was not allocated (562.0 MiB free cache;
                                    reserved 0 MiB -> 1,114.0 MiB, live back to 552.0 MiB): held by the allocator, not
                                    by the program; setup's call sites not known (step 1's recorded peak, 2,208.3 MiB,
                                    is not setup's)
  GPU peak baseline
                  built             built at step 2: 490 entries in 6 sequences (matched by order); step 1 -> 2 match
                                    confidence 99.9%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `GPU peak 2,208.3 MiB` and `step 1 in backward`: the exact peak and its phase.
- `INTERMEDIATE 992.0 MiB 45% of the peak`: memory still held, not transient, at the backward peak.
- `call site 1,088.0 MiB DefaultAllocMixin.allocate:59; INTERMEDIATE 992.0 MiB + TEMPORARY 96.0 MiB`:
  FSDP's reduce buffers; 992 MiB is exactly 31 x 32 MiB, one fp32 reduce output per layer.
- `call site 512.0 MiB _to_dtype_if_needed:177; AUTOGRAD`: the bf16 gradients cast from them.

### memsage preflight report

`memsage preflight --torch --steps 8`, bug program, 2026-12-05, two torchrun ranks; the summary covers
both ranks, and the report after it is rank 0's (rank 1's is the same). Earlier MemSage builds gave no
finding here: they counted every storage last used and released within one backward as autograd's own,
and FSDP frees these buffers from a callback that runs inside backward.

| | |
|---|---|
| MemSage build | MemScope analysis and deep provider, built with CUDA 13.0 |
| Python | CPython 3.12.8 |
| PyTorch | 2.14.1+cu130 |
| Libraries | NCCL 2.30.7 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.112.07 |

```text
preflight: WARN
  Model bound automatically: FSDPSequential and SGD (custom loop).
  [warn] Ranks sharing one GPU
      GPU cuda:0 (GPU-…) is used by 2 ranks on one host: rank 0 holds 2.7 GiB, and rank 1 holds 2.7 GiB on it too (PyTorch reserved memory, the largest at a sample).
      Checked over 8 steps (7.8 s).
      -> Each rank should keep its memory on its own GPU: call torch.cuda.set_device(local_rank) before any CUDA work, and load models with device_map={"": local_rank} or without device_map.
  [warn] GPU memory outside the PyTorch allocator
      rank 1: 1 NCCL communicator with one rank holds 388.0 MiB of device memory on cuda:0, as of step 8: one rank has no peer, so its transport buffers are never used.
      Also (rank 0): 1 NCCL communicator with one rank holds 388.0 MiB of device memory on cuda:0, as of step 8: one rank has no peer, so its transport buffers are never used.
      Outside the allocator at step 8, ranks 0-1 cuda:0: NCCL 1.5 GiB (2 communicators in the registry), libcublas.so.13 16.3 MiB.
      Where it was allocated:
        NCCL 768.0 MiB in 384 allocations at initChannel (channel.cc:44, 48, 60) <- setupChannel (init.cc:793) <- initTransportsRank (init.cc:1555)
        NCCL 640.0 MiB in 64 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:228) <- p2pRecvProxySetup (transport/p2p.cc:724) <- proxyProgressAsync (proxy.cc:1587)
        NCCL 128.0 MiB in 64 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:228) <- p2pSendProxySetup (transport/p2p.cc:707) <- proxyProgressAsync (proxy.cc:1587)
        24.3 MiB in 10 more allocations elsewhere (see --json)
      Checked over 8 steps (7.8 s).
      Not checked: GPU memory outside the PyTorch allocator — some step boundaries had no complete, validated ledger snapshot, so the judged steps have gaps.
      Not checked: GPU memory outside the PyTorch allocator — two imports of one shared allocation cannot be linked, so imported bytes may count it twice.
      Not checked: GPU memory outside the PyTorch allocator — a PyTorch allocator segment matched no driver allocation the ledger saw.
      -> Use an NCCL release with NVIDIA/nccl 75cf8f6f (one-rank communicators made cheap), or avoid NCCL for one-rank groups: skip their collectives, or create them with backend='gloo'. With NCCL_CUMEM_ENABLE=0 (or wherever cuMem is unavailable) NCCL also allocates its 512 MiB NET proxy pool for them.
      note: rank 1: 128 VMM imported objects stayed open over the window on cuda:0 (long-lived sharing keeps its handles)
      note: rank 0: 128 VMM imported objects stayed open over the window on cuda:0 (long-lived sharing keeps its handles)
  [warn] GPU memory held across a peak after its last use
      992.0 MiB of GPU memory stayed allocated across the peak of step 2 (2,208.3 MiB) after its last observed use:
  992.0 MiB in 31 storages (the largest 32.0 MiB), each last used by aten::to in backward of step 2; each released in backward of step 2 by a callback at the end of backward, not by autograd; allocated by aten::empty (14 times)
      Checked over 8 steps (7.8 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier. Where no holder is named and the last use was in backward: an output stored with its autograd graph (a loss, logits or log-probabilities appended to a list) can keep it. If no later backward needs the graph, store its detach() and drop other references to the graph, such as the loss. Where several storages of one kind were last used in backward and released later, not by autograd, something else kept them until then: the program's own hook, callback or a variable still referring to them, or a sharding library (FSDP, DeepSpeed ZeRO-3) whose reduce buffers, casts or gathered parameters stay allocated after their last use until a backward hook, a callback at the end of backward or its step frees them. MemSage does not see which. For a library's, check its settings that keep them (a separate reduce dtype, resharding, a limit on live parameters) and whether a newer release frees them after use. A retained autograd graph keeps its saved tensors the same way.
  Delayed free at _fsdp_collectives.py:762 (foreach_reduce): `unsharded_grad` holds 32.0 MiB in 1 Tensor on cuda:0, 1%
  of the 2.2 GiB peak of tracked CUDA bytes on cuda:0; foreach_reduce does not read it again but keeps it until
  foreach_reduce returns (pid <pid>)
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 8 steps (7.8 s).
      note: MemSage ran a garbage collection at every step boundary of the window (16 in all, 0.76 s per process); those steps ran with this memory freed
  [skip] 2 checks not decided (why: --json): Redundant copies under sharding; Losses, gradients and parameter updates with no learning signal

memsage · torch preflight · snapshot · rank 0 · <host> · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

IMPACT
  GPU growth      none seen         8 steps watched

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      2,208.3 MiB       tracked peak 2,208.3 MiB at step 1 in backward; this run's FSDP2 policy: param_dtype
                                    bfloat16, reduce_dtype float32, mesh 1x2 (replicate, shard); by category below, from
                                    step 1's startup peak; the peak is the highest bytes at an analysed point on this
                                    device; devices are never summed
    INTERMEDIATE  992.0 MiB         45% of the tracked peak
    AUTOGRAD      544.0 MiB         25% of the tracked peak
    ACTIVATION    528.3 MiB         24% of the tracked peak
    TEMPORARY     128.0 MiB         6% of the tracked peak
    call site     1,088.0 MiB       DefaultAllocMixin.allocate:59; INTERMEDIATE 992.0 MiB + TEMPORARY 96.0 MiB; 49% of
                                    the tracked peak; from step 1's startup peak
    call site     512.0 MiB         _to_dtype_if_needed:177; AUTOGRAD; 23% of the tracked peak
    call site     512.0 MiB         FSDPParam._init_sharded_param:340 (torch) <- run:41 <- run:71 <- main:115;
                                    ACTIVATION; 23% of the tracked peak
    call site     64.0 MiB          MmBackward0 ← Linear.forward:134 (torch) <- run:53 <- run:71 <- main:115; AUTOGRAD
                                    32.0 MiB + TEMPORARY 32.0 MiB; 3% of the tracked peak
    call site     32.0 MiB          Linear.forward:134 (torch) <- run:53 <- run:71 <- main:115; ACTIVATION; 1% of the
                                    tracked peak
  cuda:0 outside the step
                  1,040.0 MiB       tracked requested bytes, not in the step peaks; setup 1,040.0 MiB (until the first
                                    training signal; includes step 1's forward); at its end reading, 562.0 MiB of
                                    reserved memory gained while it was open was not allocated (562.0 MiB free cache;
                                    reserved 0 MiB -> 1,114.0 MiB, live back to 552.0 MiB): held by the allocator, not
                                    by the program; setup's call sites not known (step 1's recorded peak, 2,208.3 MiB,
                                    is not setup's)
  optimizer       SGD foreach (inferred)
                                    configuration, not what executed
  FSDP2 policy    param_dtype bfloat16, reduce_dtype float32, mesh 1x2 (replicate, shard)
                                    32 units

EVIDENCE  observed
  allocation site step 1 · no Python frame, allocated by aten::_to_copy
                  512.0 MiB (partial: partial from arming)
                                    32 × 16.0 MiB; allocated since the recording started before the first optimizer
                                    step, still live at the step-1 optimizer post-hook, process-wide; partial from
                                    arming
  5 more recorded entries with --verbose

NEXT
  → HTML report
    memsage report <capture> --html report.html
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

```

Key lines:

- `[warn] GPU memory held across a peak after its last use`: `992.0 MiB in 31 storages (the largest 32.0 MiB), each last used by aten::to in backward of step 2; each released ... by a callback at the end of backward, not by autograd`. The same finding repeats at steps 3 to 8. This is consistent with the 31 layers' fp32 reduce outputs: their count and size match, and in Part 1's analysis their last use is the cast to bf16.
- `GPU 0 peak 2,208.3 MiB` at step 1 in backward, the same peak `run` reports; `call site 1,088.0 MiB DefaultAllocMixin.allocate:59; INTERMEDIATE 992.0 MiB + TEMPORARY 96.0 MiB`: where the held buffers were allocated.
- `GPU growth none seen 8 steps watched`: nothing grows; the memory is held within each step.
- `1 NCCL communicator with one rank holds 388.0 MiB`: a separate cost of the (1, 2) mesh's size-1 replicate dimension, not the reduce buffers.

The control (1-D mesh), run once the same way: its check of memory held across a peak passes. Its
only warning is `Ranks sharing one GPU`; the memory outside the PyTorch allocator is informational
there.

### How MemSage points to the problem

`preflight` warns about the symptom directly: 31 storages of 32 MiB that stay allocated across the
backward peak after their last use and are freed only when backward ends. `run`'s report
shows a matching nearly 1 GiB of FSDP reduce buffers still alive as intermediates at the end of
backward, a multiple of one layer's 32 MiB fp32 gradient shard, next to the bf16 gradients from
`_to_dtype_if_needed`. Reduce buffers that accumulate per layer instead of being freed after each
cast tell a user that something keeps every layer's fp32 reduce output until backward ends; on an
HSDP mesh that is the all-reduce state. Since upstream keeps the hold on purpose, the practical
option shown here is a 1-D mesh where HSDP is not needed (peak 1,232.5 MiB).

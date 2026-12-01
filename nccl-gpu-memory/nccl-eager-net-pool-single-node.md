# NCCL: the eager connect path allocates the 512 MiB NET shared pool on a single node

[← nccl-gpu-memory](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | NCCL GPU memory |
| Application | NCCL 2.32.3 at `3e46c089` (`master`), built from source |
| Upstream report | [NVIDIA/nccl PR #2547](https://github.com/NVIDIA/nccl/pull/2547), "NET: create shared send buffers on first use only", open (not merged on 2026-11-22); the multi-rank form of [NVIDIA/nccl#2363](https://github.com/NVIDIA/nccl/issues/2363) |
| Fix / control | The same tree with PR #2547's diff (`src/init.cc`, -7 +2) |
| MemSage status | Reported |

### Summary

On NCCL's eager connect path (`NCCL_RUNTIME_CONNECT=0`), communicator init allocates the shared NET send
pool in GPU memory, 512 MiB at 64 channels, for every communicator. On a single node no connection uses
NET, so the pool has no user. With two ranks on one node and `NCCL_CUMEM_ENABLE=0`, each rank holds
1,518.0 MiB outside PyTorch's allocator against 1,006.0 MiB with the fix: 512.0 MiB per rank, 1 GiB for
the job. The dev fix for #2363 skips the pool only for one-rank communicators.

### Root cause

In `initTransportsRank` (`src/init.cc`), the eager path calls `ncclProxyConnect(TRANSPORT_NET)` and then
`ncclProxyCallBlocking(..., ncclProxyMsgSharedInit, &comm->p2pnChannels, ...)` for the local proxy and
for every PXN proxy. That reaches `sharedNetBuffersInit()` in `src/transport/net.cc`, which allocates
the pool whether or not any connection will use NET. PR #2547 removes the two calls; the pool is then
created on demand when a shared NET connection is set up, as on the runtime connect path.

### Reproduction

- Two ranks of one `torchrun --standalone --nproc-per-node 2` job, both on one GPU
  (`NCCL_MULTI_RANK_GPU_ENABLE=1`; their connections are intra-node P2P). An fp32 `Linear(4096, 4096)`
  trained with SGD for 8 steps, `dist.all_reduce(grad)` each step; the first all-reduce creates the
  communicator.
- Bug: NCCL at `3e46c089`. Control: the same tree with PR #2547's diff.
- Settings: `NCCL_RUNTIME_CONNECT=0 NCCL_CUMEM_ENABLE=0` (primary), `NCCL_RUNTIME_CONNECT=0` (cuMem on),
  and defaults (runtime connect: no pool in either arm).
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.11.0+cu130, CPython 3.12.7.

### Measured impact

Measured without MemSage; 18 of 18 launches as expected, identical in every repeat. "External" is the
process's GPU memory (NVML) minus PyTorch's reserved bytes, per rank.

| Setting | Bug external | Pool per rank | Fixed external | Pool | Drop |
|---|---|---|---|---|---|
| `NCCL_RUNTIME_CONNECT=0 NCCL_CUMEM_ENABLE=0` | 1,518.0 MiB | 536,870,912 B (`sharedNetBuffersInit`) | 1,006.0 MiB | none | 512.0 MiB |
| `NCCL_RUNTIME_CONNECT=0` | 1,906.0 MiB | 536,870,912 B (shareable buffer) | 1,394.0 MiB | none | 512.0 MiB |
| Defaults | 1,394.0 MiB | none | 1,394.0 MiB | none | 0.0 MiB |

PyTorch's reserved bytes did not change at the first collective in any launch.

### Limitations

- One host, one GPU, two ranks on it; PXN proxies (several nodes and NICs) are not exercised.
- The control is an open PR, not a merged fix.
- Only NCCL 2.32.3 is run.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` charges 1,280.1 MiB of GPU memory outside PyTorch's allocator
to NCCL on each rank ("NCCL 1.3 GiB"), and names 512.0 MiB of it in 1 allocation at
`sharedNetBuffersInit` (`transport/net.cc:694`): NCCL's NET proxy pool, on a single-node job. It gives
no warning about this memory, because one run does not show that the pool is unused. `memsage run
--torch` gave no verdict on this memory ("outside-allocator memory not judged (too few points)").

### How it was run

With `NCCL_RUNTIME_CONNECT=0 NCCL_CUMEM_ENABLE=0`, two ranks on one GPU under `torchrun`.
`memsage preflight --torch` on the bug, one launch on 2026-11-22; `memsage run --torch` on the bug,
3 launches the same day on an earlier build (the report below is the first).

| | |
|---|---|
| MemSage build | 1.0.0 development builds: `5efbc4f3` (`preflight`); `d87fda2e` (`run`) |
| Python | CPython 3.12.7 |
| PyTorch | 2.11.0+cu130 |
| NCCL | 2.32.3 at `3e46c089` |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB; two ranks on one GPU |

### memsage run report

`memsage run --torch` on the bug, MemSage `d87fda2e`, 2026-11-22, first of 3 launches. The full
rendered report (both ranks' summary, then rank 0's report).

```text
memsage · torch · job 2790debf-b6dc-428e-85a3-49fdad11af0b · 2 artifacts on 1 host · overhead not measured
────────────────────────────────────────────────────────────────────────────
RANKS  each artifact on its own; never summed
  rank    host                      job                   attempt       status        growthnot freedGPU peakfailure
  0       <host>                     2790debf-b6dc-428e-85a3- 0             NO SUSTAINED GROWTH --465.3 MiB-
  1       <host>                     2790debf-b6dc-428e-85a3- 0             NO SUSTAINED GROWTH --465.3 MiB-

COVERAGE
  2 artifacts, each read independently and grouped by --rdzv-id and overlapping lifetimes; values are never summed
  across ranks; event order across hosts is unknown

rank 0 on <host>, chosen as the highest-precedence status (no sustained growth), then the lowest rank
memsage · torch · rank 0 · <host> · overhead not measured   collector 24.5 ms CPU/s, peak RSS 75.1 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       1,716.0 MiB       highest resident memory of the training process
  /dev/shm        65.3 MiB          1 files this job maps or holds; mount 0% of 31,175.4 MiB used

GPU MEMORY
  GPU peak        465.3 MiB         highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  465.3 MiB         the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   476.0 MiB         allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  465.3 MiB         tracked requested bytes; step 1 in after backward; steady 146.3 MiB in backward
                                    (steps 2-3), +319.0 MiB; startup 465.3 MiB in after backward; peak moved 1 times,
                                    last after backward -> backward at step 2
    TEMPORARY     320.0 MiB         69% of the peak
    AUTOGRAD      72.1 MiB          16% of the peak
    PARAMETER     64.0 MiB          14% of the peak
    ACTIVATION    8.1 MiB           2% of the peak
    call site     256.0 MiB         main:151 <- <module>:177; TEMPORARY; 55% of the peak; from step 1's startup peak
    call site     72.1 MiB          MmBackward0 ← Linear.forward:134 (torch) <- main:134 <- <module>:177; AUTOGRAD; 16%
                                    of the peak
    call site     64.0 MiB          Linear.__init__:109 (torch) <- main:127 <- <module>:177; PARAMETER; 14% of the peak
    call site     64.0 MiB          main:138 <- <module>:177; TEMPORARY; 14% of the peak
    call site     8.1 MiB           Linear.forward:134 (torch) <- main:134 <- <module>:177; ACTIVATION; 2% of the peak
  cuda:0 allocator at peak
                  476.0 MiB         reserved; read at the boundary after step 1; allocated 145.3 MiB, active 145.3 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 330.7 MiB: 6.7
                                    MiB in split blocks, 324.0 MiB other; outside the allocator unavailable (no target
                                    process sample)
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  75.1 MiB          tracked requested bytes, not in the step peaks; setup 75.1 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 465.3 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 17 entries in 2 sequences (matched by order); step 1 -> 2 match
                                    confidence 100.0%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>/<host>.98a786cf1002/rank-0.0
    machine-readable: memsage report --json <capture>/<host>.98a786cf1002/rank-0.0
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  LEAK CHECK INCONCLUSIVE                                           ║
║     Evidence: no suspect found: the growth windows recorded no     ║
║               exact counts; no holder pass ran; the window         ║
║               results index could not be verified                  ║
╚════════════════════════════════════════════════════════════════════╝
Status: LEAK CHECK INCONCLUSIVE
```

Key lines:

- `NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)` on both ranks.
- `cuda:0 outside the allocator unavailable (too few points)`: run mode does not see the pool at all;
  its GPU peak (465.3 MiB) is PyTorch's allocator only.

### memsage preflight report

`memsage preflight --torch` on the bug, MemSage `5efbc4f3`, 2026-11-22. The `torchrun` agent's own
traceback when preflight stops it at `--steps 5`, rank 1's interim sites and rank 1's snapshot are cut
(`[...]`); the checks at the end cover both ranks.

```text
preflight: recording until the target exits, 5 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
GPU preflight process-3065115-5abc9850a69d: unavailable segmented_spool_uncertified
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites declined (cuda_not_initialized)
  Process native aggregate (all devices, not per device): CUDA allocations=0, frees=0, dropped=0, unmatched=0, incomplete=1; spool drops 0; budget exhausted False
  Live storage cut: not_collected
    Full inventory: <capture>/<host>.a47504fafcb5/training/process-3065115-5abc9850a69d/live-storage.json
  Details: <capture>/<host>.a47504fafcb5/training/process-3065115-5abc9850a69d/analysis.json
  (reported while the target was still training; the final report is written when it exits)
GPU preflight process-3065326-bc9d5a75fcd3: measured 
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3 shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
    note: coverage assumes memsage's allocator-history settings stayed in place between boundaries
    note: another thread allocating during a snapshot can move a block to the next step
    Step 1 (allocated since the recording started before the first optimizer step, still live at the step-1 optimizer post-hook, process-wide; partial from arming): 80.3 MiB in 8 blocks
      8.1 MiB  2 blocks, most often 8.1 MiB (1 of them)  nccl/nccl-eager-net-pool-single-node/scenario.py:134 in main
      20 KiB  4 blocks, most often 4 KiB (3 of them)  nccl/nccl-eager-net-pool-single-node/scenario.py:155 in main
      72.1 MiB  2 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 2 (allocated since the step-1 post-hook, still live at the step-2 optimizer post-hook, process-wide; covered): 64.0 MiB in 2 blocks
      4 B  1 × 4 B  nccl/nccl-eager-net-pool-single-node/scenario.py:134 in main
      64.0 MiB  1 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 3 (allocated since the step-2 post-hook, still live at the step-3 optimizer post-hook, process-wide; covered): 64.0 MiB in 2 blocks
      4 B  1 × 4 B  nccl/nccl-eager-net-pool-single-node/scenario.py:134 in main
      64.0 MiB  1 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Allocation sites, not holders: where the bytes were allocated, not what keeps them alive.
  GPU 0: peak 487,849,988 B; final 152,305,668 B
  4 more step comparisons in analysis.json (analysis.increments)
  Process native aggregate (all devices, not per device): CUDA allocations=78, frees=72, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: not_collected
    Full inventory: <capture>/<host>.a47504fafcb5/training/process-3065326-bc9d5a75fcd3/live-storage.json
  Limitation: Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
  Details: <capture>/<host>.a47504fafcb5/training/process-3065326-bc9d5a75fcd3/analysis.json
  (reported while the target was still training; the final report is written when it exits)
[...]
memsage · torch preflight · snapshot · process-3065115-5abc9850a69d · overhead not measured
────────────────────────────────────────────────────────────────────────────
UNAVAILABLE  capture unavailable
No GPU training capture (segmented_spool_uncertified)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  No per-device GPU peak was recorded.

COVERAGE
  step changes unavailable (unavailable: segmented_spool_uncertified)
  allocation sites declined (cuda_not_initialized)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture>/<host>.a47504fafcb5 --verbose
    machine-readable: memsage report <capture>/<host>.a47504fafcb5 --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
memsage · torch preflight · snapshot · rank 0 · <host> · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      465.3 MiB         tracked peak 465.3 MiB at step 1 in after backward; by category below, from step 1's
                                    startup peak; the peak is the highest bytes at an analysed point on this device;
                                    devices are never summed
    TEMPORARY     320.0 MiB         69% of the tracked peak
    AUTOGRAD      72.1 MiB          16% of the tracked peak
    PARAMETER     64.0 MiB          14% of the tracked peak
    ACTIVATION    8.1 MiB           2% of the tracked peak
    call site     256.0 MiB         main:151 <- <module>:177; TEMPORARY; 55% of the tracked peak; from step 1's startup
                                    peak
    call site     72.1 MiB          MmBackward0 ← Linear.forward:134 (torch) <- main:134 <- <module>:177; AUTOGRAD; 16%
                                    of the tracked peak
    call site     64.0 MiB          main:138 <- <module>:177; TEMPORARY; 14% of the tracked peak
    call site     64.0 MiB          Linear.__init__:109 (torch) <- main:127 <- <module>:177; PARAMETER; 14% of the
                                    tracked peak
    call site     8.1 MiB           Linear.forward:134 (torch) <- main:134 <- <module>:177; ACTIVATION; 2% of the
                                    tracked peak
  cuda:0 outside the step
                  75.1 MiB          tracked requested bytes, not in the step peaks; setup 75.1 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 465.3 MiB, is not setup's)

EVIDENCE  observed
  allocation site step 1 · nccl/nccl-eager-net-pool-single-node/scenario.py:134 in main
                  8.1 MiB (partial: partial from arming)
                                    2 blocks, most often 8.1 MiB (1 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  3 more recorded entries with --verbose

COVERAGE
  allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3
  shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture>/<host>.a47504fafcb5 --verbose
    machine-readable: memsage report <capture>/<host>.a47504fafcb5 --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
[...]
Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>/<host>.a47504fafcb5/training
preflight: WARN
  Model bound automatically: Linear and SGD (custom loop).
  [skip] Redundant copies under sharding
      Sharding redundancy could not be decided.
      Checked over 5 steps (1.7 s).
      Not checked: sharding redundancy — the ranks run a model with no recognised distributed wrapper, so replication cannot be confirmed.
      note: Each rank's evidence is in --json.
  [warn] Ranks sharing one GPU
      GPU cuda:0 (GPU-…) is used by 2 ranks on one host: rank 0 holds 476.0 MiB, and rank 1 holds 476.0 MiB on it too (PyTorch reserved memory, the largest at a sample).
      Checked over 5 steps (1.7 s).
      -> Each rank should keep its memory on its own GPU: call torch.cuda.set_device(local_rank) before any CUDA work, and load models with device_map={"": local_rank} or without device_map.
  [skip] Requested optimizations that did not run
      No optimization this check can observe was requested.
      Checked over 5 steps (1.7 s).
      Not checked: requested optimizations — the model's readable configuration requests no optimization this check can observe.
      note: torch 2.11.0+cu130 was observed, but the check was tested with torch 2.14.
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 5, per rank (ranks 0-1): NCCL 1.3 GiB, libcublas.so.13 16.3 MiB; not growing.
      Outside the allocator at step 5, rank 1 cuda:0: NCCL 1.3 GiB (1 communicator in the registry; survival judged), PyTorch other 0.0 MiB, libcublas.so.13 16.3 MiB.
      Where it was allocated:
        NCCL 640.0 MiB in 64 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:250) <- p2pRecvProxySetup (transport/p2p.cc:728) <- proxyProgressAsync (proxy.cc:1633)
        NCCL 512.0 MiB in 1 allocation at sharedNetBuffersInit (transport/net.cc:694) <- proxySharedInit (transport/net.cc:747) <- proxyProgressAsync (proxy.cc:1644)
        NCCL 128.0 MiB in 64 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:250) <- p2pSendProxySetup (transport/p2p.cc:711) <- proxyProgressAsync (proxy.cc:1633)
        NCCL 0.1 MiB in 194 more allocations elsewhere (see --json)
        libcublas.so.13 16.0 MiB in 2 allocations at libcublas.so.13+0x5b45ee <- libcublas.so.13+0x585c43 <- libcublas.so.13+0x5c38d3
        libcublas.so.13 0.3 MiB in 4 more allocations elsewhere (see --json)
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 1.3 GiB (1 communicator in the registry; survival judged), PyTorch other 0.0 MiB, libcublas.so.13 16.3 MiB.
      Where it was allocated:
        NCCL 640.0 MiB in 64 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:250) <- p2pRecvProxySetup (transport/p2p.cc:728) <- proxyProgressAsync (proxy.cc:1633)
        NCCL 512.0 MiB in 1 allocation at sharedNetBuffersInit (transport/net.cc:694) <- proxySharedInit (transport/net.cc:747) <- proxyProgressAsync (proxy.cc:1644)
        NCCL 128.0 MiB in 64 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:250) <- p2pSendProxySetup (transport/p2p.cc:711) <- proxyProgressAsync (proxy.cc:1633)
        NCCL 0.1 MiB in 194 more allocations elsewhere (see --json)
        libcublas.so.13 16.0 MiB in 2 allocations at libcublas.so.13+0x5b45ee <- libcublas.so.13+0x585c43 <- libcublas.so.13+0x5c38d3
        libcublas.so.13 0.3 MiB in 4 more allocations elsewhere (see --json)
      Checked over 5 steps (1.7 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
      note: rank 1: 128 IPC mappings stayed open over the window on cuda:0 (long-lived sharing keeps its handles)
      note: rank 0: 128 IPC mappings stayed open over the window on cuda:0 (long-lived sharing keeps its handles)
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (1.7 s).
      note: MemSage ran a garbage collection at every step boundary of the window (10 in all, 0.36 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>/<host>.a47504fafcb5
capture: 1 + 2 processes, 4.9 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `[info] GPU memory outside the PyTorch allocator`: `per rank (ranks 0-1): NCCL 1.3 GiB ... not
  growing` (1,342,281,832 B, 1,280.1 MiB, per rank in the JSON).
- `NCCL 512.0 MiB in 1 allocation at sharedNetBuffersInit (transport/net.cc:694) <- proxySharedInit
  (transport/net.cc:747)` on both ranks: the NET proxy pool.
- `preflight: WARN` comes from `[warn] Ranks sharing one GPU`, which the case sets up on purpose; the
  memory check is `[info]`.

### How MemSage points to the problem

The report shows that 1.3 GiB per rank sits outside PyTorch's allocator, charges it to NCCL, and lists
a single 512.0 MiB allocation at `sharedNetBuffersInit` in `transport/net.cc`: NCCL's NET proxy pool. A
user who sees a NET pool on a single-node job, where every connection is P2P, has the lead to the eager
connect path's unconditional `SharedInit` call, which PR #2547 removes. The report does not itself say
the pool is unused.

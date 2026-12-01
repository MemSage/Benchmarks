# NCCL: collective connections keep an LL128 buffer that no communicator can select

[← nccl-gpu-memory](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | NCCL GPU memory |
| Application | NCCL 2.32.3 at `3e46c089` (`master`, 2026-10-08), built from source |
| Upstream report | [NVIDIA/nccl#2548](https://github.com/NVIDIA/nccl/issues/2548), open RFE |
| Fix / control | [PR #2559](https://github.com/NVIDIA/nccl/pull/2559), open, "Skip LL128 buffers where no comm can select LL128" (stacked on [PR #2546](https://github.com/NVIDIA/nccl/pull/2546)); the whole PR diff on the same base |
| MemSage status | Reported |

### Summary

Every NCCL connection's receive block holds one buffer per protocol: LL, LL128 and Simple. When LL128
is ruled out for the communicator, as `NCCL_PROTO=^LL128` does, the tuner never selects it, but every
collective connection still allocates its LL128 slice. With two ranks on one GPU and 64 channels, each
rank keeps 64 receive blocks of 10 MiB instead of 6 MiB: 256 MiB per rank that no kernel can read.
Memory outside PyTorch's allocator is 1,394.0 MiB per rank against 1,138.0 MiB with the fix.

### Root cause

`isLL128Enabled` (`src/tuning/cost_model.cc`) can disable LL128 for a whole communicator (PCIe
intra-node path, mixed compute capability below Hopper, compute capability below 70, a poor network
path, or `NCCL_PROTO` excluding LL128). The transports size their buffers without that decision:
`p2pRecvSetup` (`src/transport/p2p.cc`) adds `comm->buffSizes[p]` for every protocol, so each
write-mode receive block is 4 KiB of header + 512 KiB LL + 4.69 MiB LL128 + 4 MiB Simple, rounded to
10 MiB. PR #2559 decides per resource family whether any communicator sharing the connections could
ever select LL128, lets `NCCL_PROTO` override it, and skips the slice when none can;
`NCCL_LL128_BUFFERS=1` restores the old layout.

### Reproduction

- Two torchrun ranks on one GPU (`NCCL_MULTI_RANK_GPU_ENABLE=1`), connected via P2P over cuMem. 8
  training steps of an fp32 `Linear(4096, 4096)` with SGD and a gradient all-reduce; in step 1, the
  issue's sweep: AllReduce from 8 B to 8 MiB (21 sizes x 8 iterations = 168 collectives).
- Arms: `bug` (`3e46c089`), `fixed` (the PR), and `restore` (the fixed build with
  `NCCL_LL128_BUFFERS=1`). Settings: `NCCL_PROTO=^LL128` (primary) and defaults.
- Deviations: on one GPU the bug is triggered only through `NCCL_PROTO=^LL128`; the issue's
  mixed-compute-capability and PCIe triggers need two GPUs.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.11.0+cu130, CPython 3.12.7.

### Measured impact

Measured without MemSage; 18 of 18 launches as expected, identical in every repeat and on both ranks.
"External" is the process's GPU memory (NVML) minus PyTorch's reserved bytes.

| Setting | Arm | External per rank | P2P blocks per rank | Tuner choices (176 all-reduces) |
|---|---|---|---|---|
| `NCCL_PROTO=^LL128` | bug | 1,394.0 MiB | 64 x 10 MiB + 64 x 2 MiB | LL 152, SIMPLE 24 |
| `NCCL_PROTO=^LL128` | fixed | 1,138.0 MiB | 64 x 6 MiB + 64 x 2 MiB | LL 152, SIMPLE 24 |
| `NCCL_PROTO=^LL128` | restore | 1,394.0 MiB | 64 x 10 MiB + 64 x 2 MiB | LL 152, SIMPLE 24 |
| Defaults | all three | 1,394.0 MiB | 64 x 10 MiB + 64 x 2 MiB | LL 152, SIMPLE 24 |

The fix removes exactly 64 x 4 MiB = 256.0 MiB per rank, and the PR's own switch puts it back in the
same binary. LL128 is never selected in either setting. With defaults the PR changes nothing, as
intended: there the slice is selectable.

### Limitations

- One host, one GPU, two ranks on it; the issue's other triggers are not run.
- The control is an open PR, and it also contains PR #2546 (send/recv); this case runs collectives only.
- SHM blocks and dedicated NET banks, which the PR also trims, are not exercised.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` charges 1,156.0 MiB per rank of GPU memory outside PyTorch's
allocator to NCCL ("NCCL 1.1 GiB"), 640.0 MiB of it in 64 receive blocks at
`ncclP2pAllocateShareableBuffer` (`transport/p2p.cc:231`) under `p2pRecvProxySetup`: 10 MiB per
channel, which carries the LL128 slices the communicator cannot use. It gives no warning, because one
run does not show that the slices are unusable. `memsage run --torch` gave no verdict on this memory
("outside-allocator memory not judged (too few points)").

### How it was run

With `NCCL_PROTO=^LL128`, two ranks on one GPU. `memsage preflight --torch --steps 5` on the bug, one
launch on 2026-11-22; `memsage run --torch` on the bug, one launch the same day on an earlier build.

| | |
|---|---|
| MemSage build | 1.0.0 development builds: `5efbc4f3` (`preflight`); `d87fda2e` (`run`) |
| Python | CPython 3.12.7 |
| PyTorch | 2.11.0+cu130 |
| NCCL | 2.32.3 at `3e46c089` |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB; two ranks on one GPU |

### memsage run report

`memsage run --torch` on the bug, MemSage `d87fda2e`, 2026-11-22. Rank 0's full rendered report
(rank 1's is the same).

```text
memsage · torch · rank 0 · <host> · overhead not measured   collector 22.9 ms CPU/s, peak RSS 79.2 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       1,698.3 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        163.3 MiB         highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  163.3 MiB         the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   178.0 MiB         allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  163.3 MiB         tracked requested bytes; step 1 in after backward; steady 162.2 MiB in backward
                                    (steps 2-3), +1.0 MiB; startup 163.3 MiB in after backward; peak moved 1 times, last
                                    after backward -> backward at step 2
    AUTOGRAD      72.1 MiB          44% of the peak
    PARAMETER     64.0 MiB          39% of the peak
    INPUT         17.0 MiB          10% of the peak
    ACTIVATION    8.1 MiB           5% of the peak
    TEMPORARY     2.0 MiB           1% of the peak
    call site     72.1 MiB          MmBackward0 ← Linear.forward:134 (torch) <- main:148 <- <module>:185; AUTOGRAD; 44%
                                    of the peak; from step 1's startup peak
    call site     64.0 MiB          Linear.__init__:109 (torch) <- main:140 <- <module>:185; PARAMETER; 39% of the peak
    call site     16.0 MiB          main:143 <- <module>:185; INPUT; 10% of the peak
    call site     8.1 MiB           Linear.forward:134 (torch) <- main:148 <- <module>:185; ACTIVATION; 5% of the peak
    call site     2.0 MiB           main.<locals>.<genexpr>:157 <- main:157 <- <module>:185; TEMPORARY; 1% of the peak
  cuda:0 allocator at peak
                  178.0 MiB         reserved; read at the boundary after step 1; allocated 161.3 MiB, active 161.3 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 16.7 MiB: 10.7
                                    MiB in split blocks, 6.0 MiB other; outside the PyTorch allocator ~1,720.0 MiB
                                    (target-process NVML, sampled 0.1 s later)
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  91.1 MiB          tracked requested bytes, not in the step peaks; setup 91.1 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 163.3 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 37 entries in 2 sequences (matched by order); step 1 -> 2 match
                                    confidence 98.6%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>/rank-0
    machine-readable: memsage report --json <capture>/rank-0
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  LEAK CHECK INCONCLUSIVE                                           ║
║     Evidence: no suspect found: the growth windows recorded no     ║
║               exact counts; no holder pass ran                     ║
╚════════════════════════════════════════════════════════════════════╝
  Top live site : allocations with no Python frame: 42.8 MiB of 43.6 MiB
                  allocated in window 1 were live at its close (uncertain: that
                  window's live count is indeterminate: duplicate_live)
  No site       : 46.7 MiB allocated in window 1 by allocations no site covers
Status: LEAK CHECK INCONCLUSIVE
```

Key lines:

- `outside-allocator memory not judged (too few points)` and `cuda:0 outside the allocator unavailable
  (too few points)`: run mode's outside-allocator signal needs a longer job (about 17 s here).
- `outside the PyTorch allocator ~1,720.0 MiB (target-process NVML, sampled 0.1 s later)`: the memory is
  visible only as a device-wide total, not charged to NCCL.
- The GPU peak (163.3 MiB) and its call sites are the model's own; nothing in the report names NCCL.

### memsage preflight report

`memsage preflight --torch --steps 5` on the bug, MemSage `5efbc4f3`, 2026-11-22. The full output for
rank 0; rank 1's interim sites, snapshot and checks are the same and are cut (`[...]`).

```text
preflight: recording until the target exits, 5 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
preflight: recording until the target exits, 5 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
GPU preflight process-3068841-333438814c79: measured 
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3 shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
    note: coverage assumes memsage's allocator-history settings stayed in place between boundaries
    note: another thread allocating during a snapshot can move a block to the next step
    Step 1 (allocated since the recording started before the first optimizer step, still live at the step-1 optimizer post-hook, process-wide; partial from arming): 80.3 MiB in 7 blocks
      8.1 MiB  1 × 8.1 MiB  nccl/nccl-collective-unused-ll128-buffer/scenario.py:148 in main
      20 KiB  4 blocks, most often 4 KiB (3 of them)  nccl/nccl-collective-unused-ll128-buffer/scenario.py:164 in main
      72.1 MiB  2 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 2 (allocated since the step-1 post-hook, still live at the step-2 optimizer post-hook, process-wide; covered): 64.0 MiB in 1 blocks
      64.0 MiB  1 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 3 (allocated since the step-2 post-hook, still live at the step-3 optimizer post-hook, process-wide; covered): 64.0 MiB in 1 blocks
      64.0 MiB  1 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Allocation sites, not holders: where the bytes were allocated, not what keeps them alive.
  GPU 0: peak 171,180,275 B; final 169,082,872 B
  4 more step comparisons in analysis.json (analysis.increments)
  Process native aggregate (all devices, not per device): CUDA allocations=136, frees=110, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: not_collected
    Full inventory: <capture>/rank-0/<host>.f2cfef492b44/training/process-3068841-333438814c79/live-storage.json
  Limitation: Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
  Details: <capture>/rank-0/<host>.f2cfef492b44/training/process-3068841-333438814c79/analysis.json
  (reported while the target was still training; the final report is written when it exits)
[...]
memsage · torch preflight · snapshot · rank 0 · <host> · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      163.3 MiB         tracked peak 163.3 MiB at step 1 in after backward; by category below, from step 1's
                                    startup peak; the peak is the highest bytes at an analysed point on this device;
                                    devices are never summed
    AUTOGRAD      72.1 MiB          44% of the tracked peak
    PARAMETER     64.0 MiB          39% of the tracked peak
    INPUT         17.0 MiB          10% of the tracked peak
    ACTIVATION    8.1 MiB           5% of the tracked peak
    TEMPORARY     2.0 MiB           1% of the tracked peak
    call site     72.1 MiB          MmBackward0 ← Linear.forward:134 (torch) <- main:148 <- <module>:185; AUTOGRAD; 44%
                                    of the tracked peak; from step 1's startup peak
    call site     64.0 MiB          Linear.__init__:109 (torch) <- main:140 <- <module>:185; PARAMETER; 39% of the
                                    tracked peak
    call site     16.0 MiB          main:143 <- <module>:185; INPUT; 10% of the tracked peak
    call site     8.1 MiB           Linear.forward:134 (torch) <- main:148 <- <module>:185; ACTIVATION; 5% of the
                                    tracked peak
    call site     2.0 MiB           main.<locals>.<genexpr>:157 <- main:157 <- <module>:185; TEMPORARY; 1% of the
                                    tracked peak
  cuda:0 outside the step
                  91.1 MiB          tracked requested bytes, not in the step peaks; setup 91.1 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 163.3 MiB, is not setup's)

EVIDENCE  observed
  allocation site step 1 · nccl/nccl-collective-unused-ll128-buffer/scenario.py:148 in main
                  8.1 MiB (partial: partial from arming)
                                    1 × 8.1 MiB; allocated since the recording started before the first optimizer step,
                                    still live at the step-1 optimizer post-hook, process-wide; partial from arming
  1 more recorded entries with --verbose

COVERAGE
  allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3
  shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture>/rank-0/<host>.f2cfef492b44 --verbose
    machine-readable: memsage report <capture>/rank-0/<host>.f2cfef492b44 --json
    check whether growth continues in a long run (command template): memsage run --torch scenario.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>/rank-0/<host>.f2cfef492b44/training
[...]
preflight: no findings
  Model bound automatically: Linear and SGD (custom loop).
  [skip] Redundant copies under sharding
      Sharding redundancy could not be decided.
      Checked over 5 steps (1.7 s).
      Not checked: sharding redundancy — not every expected rank reported.
      Not checked: sharding redundancy — the ranks run a model with no recognised distributed wrapper, so replication cannot be confirmed.
      note: Each rank's evidence is in --json.
  [skip] Ranks sharing one GPU
      GPU sharing between ranks could not be decided.
      Checked over 5 steps (1.7 s).
      Not checked: GPU sharing between ranks — not every expected rank reported.
      note: Each rank's evidence is in --json.
  [skip] Requested optimizations that did not run
      No optimization this check can observe was requested.
      Checked over 5 steps (1.7 s).
      Not checked: requested optimizations — not every expected rank reported.
      Not checked: requested optimizations — the model's readable configuration requests no optimization this check can observe.
      note: torch 2.11.0+cu130 was observed, but the check was tested with torch 2.14.
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 5 (rank 0): NCCL 1.1 GiB, libcublas.so.13 16.3 MiB; not growing; not every rank reported.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 1.1 GiB (1 communicator in the registry; survival judged), PyTorch other 0.0 MiB, libcublas.so.13 16.3 MiB.
      Where it was allocated:
        NCCL 640.0 MiB in 64 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:231) <- p2pRecvProxySetup (transport/p2p.cc:728) <- proxyProgressAsync (proxy.cc:1633)
        NCCL 128.0 MiB in 64 allocations at initChannel (channel.cc:44) <- setupChannel (init.cc:986) <- initTransportsRank (init.cc:1814)
        NCCL 128.0 MiB in 64 allocations at initChannel (channel.cc:48) <- setupChannel (init.cc:986) <- initTransportsRank (init.cc:1814)
        NCCL 128.0 MiB in 64 allocations at initChannel (channel.cc:60) <- setupChannel (init.cc:986) <- initTransportsRank (init.cc:1814)
        NCCL 128.0 MiB in 64 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:231) <- p2pSendProxySetup (transport/p2p.cc:711) <- proxyProgressAsync (proxy.cc:1633)
        NCCL 2.0 MiB in 1 allocation at devCommSetup (init.cc:725) <- initTransportsRank (init.cc:1952) <- ncclCommInitRankFunc (init.cc:2196)
        NCCL 2.0 MiB in 1 allocation at devCommSetup (init.cc:727) <- initTransportsRank (init.cc:1952) <- ncclCommInitRankFunc (init.cc:2196)
        libcublas.so.13 16.0 MiB in 2 allocations at libcublas.so.13+0x5b45ee <- libcublas.so.13+0x585c43 <- libcublas.so.13+0x5c38d3
        libcublas.so.13 0.3 MiB in 4 more allocations elsewhere (see --json)
      Checked over 5 steps (1.7 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
      note: rank 0: 128 VMM imported objects stayed open over the window on cuda:0 (long-lived sharing keeps its handles)
  [skip] Parameters the optimizer never changed
      Whether the optimizers changed their parameters could not be decided.
      Checked over 5 steps (1.7 s).
      Not checked: parameter updates — not every expected rank reported.
      note: Each process's evidence is in --json.
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 5 steps (1.7 s).
      Not checked: GPU memory freed by garbage collection — not every expected rank reported.
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.37 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>/rank-0/<host>.f2cfef492b44
capture: 1 + 0 processes, 1050.5 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
[...]
```

Key lines:

- `[info] GPU memory outside the PyTorch allocator`: `NCCL 1.1 GiB ... not growing` (1,156.0 MiB, or
  1,212,153,856 B, in the JSON).
- `NCCL 640.0 MiB in 64 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:231) <-
  p2pRecvProxySetup`: the largest NCCL row, the receive blocks, 10 MiB per channel.
- `NCCL 128.0 MiB in 64 allocations at ... p2pSendProxySetup`: the send blocks, 2 MiB each, for scale.
- `preflight: no findings`: the check informs, it does not warn, on memory allocated once.

### How MemSage points to the problem

The report lists NCCL's memory by allocation site, and the largest row is the receive blocks: 640.0 MiB
in 64 allocations at `ncclP2pAllocateShareableBuffer` under `p2pRecvProxySetup`, 10 MiB per channel. A
user who knows the job excludes LL128 can see from that block size that each receive block still
carries an LL128 slice, which is the issue's arithmetic (4 MiB x channels) and what PR #2559 removes.
The report does not itself say which protocols a communicator can select.

# NCCL: every registered buffer costs a 2 MiB device block for a 16-byte address array

[← nccl-gpu-memory](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | NCCL GPU memory |
| Application | NCCL 2.32.3 at `3e46c089` (`master`), built from source |
| Upstream report | [NVIDIA/nccl#2565](https://github.com/NVIDIA/nccl/issues/2565), open (enhancement) |
| Fix / control | [PR #2576](https://github.com/NVIDIA/nccl/pull/2576), "Pool the IPC registration peer address arrays", open, not merged (commit `60a521b8` on `3e46c089`) |
| MemSage status | Reported |

### Summary

When a buffer registered with `ncclCommRegister` is first used over a P2P connection, NCCL allocates a
device array of the peers' remote addresses for its registration record: 16 bytes at two ranks. With
cuMem that allocation is a 2 MiB block, held until the buffer is deregistered. On the send/recv path no
kernel reads the array. Frameworks register many buffers, so the blocks add up: with 64 registered
buffers, +128.0 MiB per rank at the first send/recv, against 0 with the fix.

### Root cause

In `ipcRegisterBuffer` (`src/transport/p2p.cc:1210`), for both collective and send/recv registrations,
a record whose `regIpcAddrs.devPeerRmtAddrs` is NULL gets `ncclCudaCallocAsync(..., ipcIndexSize, ...)`
from the communicator's memory manager, which cuMem rounds up to 2 MiB. The send/recv path then uses the
host copy of the address instead. PR #2576 carves the arrays out of 2 MiB blocks shared by a
communicator's records and gives a send/recv-only record no slot.

### Reproduction

- Two torchrun ranks share one GPU (`NCCL_MULTI_RANK_GPU_ENABLE=1`), connected over P2P with cuMem, as in
  the issue. Buffers come from `ncclMemAlloc` and are registered with `ncclCommRegister` on the torch
  process group's communicator; the send/recv and all-reduce calls are torch's.
- Reproduction workload: K = 8 and 64 buffers of 12 MiB per rank; phases registration, first and second
  send/recv, all-reduce, deregistration; `ncclCommMemStats` and device memory after each.
- Diagnosis workload: 64 buffers allocated first, then 32 training steps of a `Linear(1024, 1024)`, each
  registering 2 more buffers and sending them: 4 MiB per step and rank in the bug arm.
- Bug: `3e46c089`. Control: `3e46c089` plus the PR (= `60a521b8`).
- Deviations: registration through ctypes, not torch's `register_mem_pool` (which this PCIe GPU does not
  support); two ranks on one GPU.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.11.0+cu130, CPython 3.12.7.

### Measured impact

Measured without MemSage; 12 of 12 launches as expected, the same on both ranks. NCCL total per rank
(`ncclCommMemStats`) / device used, both ranks:

| Phase | Bug, K = 8 | Fixed, K = 8 | Bug, K = 64 | Fixed, K = 64 |
|---|---|---|---|---|
| Registration | 0 / +192 MiB | 0 / +192 MiB | 0 / +1,536 MiB | 0 / +1,536 MiB |
| First send/recv | +16.0 / +32 MiB | 0 / 0 | +128.0 / +256 MiB | 0 / 0 |
| Second send/recv, all-reduce | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Deregistration | -16.0 / -32 MiB | 0 / 0 | -128.0 / -256 MiB | 0 / 0 |

The registration row is the user buffers themselves, in both arms. In the bug arm NCCL's log has one
`transport/p2p.cc:1210 (ipcRegisterBuffer) Cuda CallocAsync Size 16` per buffer at its first send/recv,
each in its own 2 MiB block; in the fixed arm none.

### Limitations

- One host, two ranks on one PCIe GPU, one buffer size; the issue's other shapes (8 local ranks, graph
  registration, PyTorch's allocator hook) are not run.
- The collective path is not exercised.
- The control is an open PR, not a released fix.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` warns on both ranks that NCCL-owned device memory grows
4.0 MiB per step over steps 3-8, and names where it is allocated: `ipcRegisterBuffer`
(`transport/p2p.cc:1210`), with the Python call site of the send/recv; its breakdown has a 28.0 MiB row
there (14 blocks of 2 MiB). The report marks its coverage of this check incomplete. `memsage run
--torch` gave no verdict on this memory ("outside-allocator memory not judged (too few points)").

### How it was run

Two ranks on one GPU, a training loop that registers 2 buffers per step. `memsage preflight --torch
--steps 8` on the bug, one launch on 2026-11-22; `memsage run --torch` on the bug, one launch the same
day on an earlier build.

| | |
|---|---|
| MemSage build | 1.0.0 development builds: `5efbc4f3` (`preflight`); `d87fda2e` (`run`) |
| Python | CPython 3.12.7 |
| PyTorch | 2.11.0+cu130 |
| NCCL | 2.32.3 at `3e46c089` |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB; two ranks on one GPU |

### memsage run report

`memsage run --torch` on the bug, MemSage `d87fda2e`, 2026-11-22. Rank 0's full rendered report.

```text
memsage · torch · rank 0 · <host> · overhead not measured   collector 27.6 ms CPU/s, peak RSS 78.4 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)
No sustained CUDA growth over steps 3-32

CPU MEMORY
  host peak       1,669.4 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        26.8 MiB          highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  30.4 MiB          the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   44.0 MiB          allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  26.8 MiB          tracked requested bytes; step 1 in backward; steady 26.8 MiB in backward (steps
                                    2-3), 0 MiB; startup 26.8 MiB in backward
    AUTOGRAD      12.1 MiB          45% of the peak
    ACTIVATION    9.1 MiB           34% of the peak
    PARAMETER     4.0 MiB           15% of the peak
    INPUT         1.3 MiB           5% of the peak
    call site     12.1 MiB          AddmmBackward0 ← Linear.forward:134 (torch) <- main:199 <- <module>:239; AUTOGRAD;
                                    45% of the peak; from step 1's startup peak
    call site     9.1 MiB           Linear.forward:134 (torch) <- main:199 <- <module>:239; ACTIVATION; 34% of the peak
    call site     4.0 MiB           Linear.__init__:109 (torch) <- main:194 <- <module>:239; PARAMETER; 15% of the peak
    call site     1.0 MiB           main:146 <- <module>:239; INPUT; 4% of the peak
    other sites   0.5 MiB           2% of the peak
  cuda:0 allocator at peak
                  44.0 MiB          reserved; read at the boundary after step 1; allocated 26.5 MiB, active 26.5 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 17.5 MiB: 17.5
                                    MiB in split blocks, 0 MiB other; outside the allocator unavailable (no target
                                    process sample)
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  14.9 MiB          tracked requested bytes, not in the step peaks; setup 14.9 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 26.8 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 22 entries in 2 sequences (matched by order); step 1 -> 2 match
                                    confidence 90.9%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>/rank-0
    machine-readable: memsage report --json <capture>/rank-0
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  NO LEAK DETECTED                                                  ║
║     Evidence: no growing site in 1 growth window                   ║
╚════════════════════════════════════════════════════════════════════╝
Status: NO LEAK DETECTED
```

Key lines:

- `NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)`: the 4 MiB-per-step growth
  is outside the allocator, which run mode did not judge in this short job.
- `NO LEAK DETECTED`: the allocator-side growth check saw nothing, as expected.

### memsage preflight report

`memsage preflight --torch --steps 8` on the bug, MemSage `5efbc4f3`, 2026-11-22. The output for rank 0;
`torchrun`'s banner, rank 1's snapshot and rank 1's checks (the same warning for rank 1) are cut
(`[...]`).

```text
preflight: recording until the target exits, 8 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
preflight: recording until the target exits, 8 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
GPU preflight process-3067152-2369fa0bb94a: measured 
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites measured for 8 steps; of the 8 kept in the record: 7 covered, 1 partial from arming, 0 not covered; 1 shown, 0 of 16 MiB or more not shown (display limit 3), 7 below 16 MiB, 0 dropped from the record (64-step cap)
    note: coverage assumes memsage's allocator-history settings stayed in place between boundaries
    note: another thread allocating during a snapshot can move a block to the next step
    Step 1 (allocated since the recording started before the first optimizer step, still live at the step-1 optimizer post-hook, process-wide; partial from arming): 21.3 MiB in 9 blocks
      9.1 MiB  2 blocks, most often 8.1 MiB (1 of them)  nccl/nccl-register-peer-array-2mib-block/scenario.py:199 in main
      40 KiB  4 blocks, most often 8 KiB (3 of them)  nccl/nccl-register-peer-array-2mib-block/scenario.py:200 in main
      12.1 MiB  3 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Allocation sites, not holders: where the bytes were allocated, not what keeps them alive.
  GPU 0: peak 28,098,569 B; final 27,795,457 B
  7 more step comparisons in analysis.json (analysis.increments)
  Process native aggregate (all devices, not per device): CUDA allocations=113, frees=103, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: not_collected
    Full inventory: <capture>/rank-0/<host>.413ec5329ef9/training/process-3067152-2369fa0bb94a/live-storage.json
  Limitation: Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
  Details: <capture>/rank-0/<host>.413ec5329ef9/training/process-3067152-2369fa0bb94a/analysis.json
  (reported while the target was still training; the final report is written when it exits)GPU preflight process-3067151-4705b3745645: measured 
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites measured for 8 steps; of the 8 kept in the record: 7 covered, 1 partial from arming, 0 not covered; 1 shown, 0 of 16 MiB or more not shown (display limit 3), 7 below 16 MiB, 0 dropped from the record (64-step cap)
    note: coverage assumes memsage's allocator-history settings stayed in place between boundaries
    note: another thread allocating during a snapshot can move a block to the next step
    Step 1 (allocated since the recording started before the first optimizer step, still live at the step-1 optimizer post-hook, process-wide; partial from arming): 21.3 MiB in 9 blocks
      9.1 MiB  2 blocks, most often 8.1 MiB (1 of them)  nccl/nccl-register-peer-array-2mib-block/scenario.py:199 in main
      40 KiB  4 blocks, most often 8 KiB (3 of them)  nccl/nccl-register-peer-array-2mib-block/scenario.py:200 in main
      12.1 MiB  3 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Allocation sites, not holders: where the bytes were allocated, not what keeps them alive.
  GPU 0: peak 28,098,569 B; final 27,795,457 B
  7 more step comparisons in analysis.json (analysis.increments)
  Process native aggregate (all devices, not per device): CUDA allocations=113, frees=103, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: not_collected
    Full inventory: <capture>/rank-1/<host>.65a465452711/training/process-3067151-4705b3745645/live-storage.json
  Limitation: Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
  Details: <capture>/rank-1/<host>.65a465452711/training/process-3067151-4705b3745645/analysis.json
  (reported while the target was still training; the final report is written when it exits)

[...]
memsage · torch preflight · snapshot · rank 0 · <host> · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      26.8 MiB          tracked peak 26.8 MiB at step 1 in backward; by category below, from step 1's
                                    startup peak; the peak is the highest bytes at an analysed point on this device;
                                    devices are never summed
    AUTOGRAD      12.1 MiB          45% of the tracked peak
    ACTIVATION    9.1 MiB           34% of the tracked peak
    PARAMETER     4.0 MiB           15% of the tracked peak
    INPUT         1.3 MiB           5% of the tracked peak
    call site     12.1 MiB          AddmmBackward0 ← Linear.forward:134 (torch) <- main:199 <- <module>:239; AUTOGRAD;
                                    45% of the tracked peak; from step 1's startup peak
    call site     9.1 MiB           Linear.forward:134 (torch) <- main:199 <- <module>:239; ACTIVATION; 34% of the
                                    tracked peak
    call site     4.0 MiB           Linear.__init__:109 (torch) <- main:194 <- <module>:239; PARAMETER; 15% of the
                                    tracked peak
    call site     1.0 MiB           main:146 <- <module>:239; INPUT; 4% of the tracked peak
    other sites   0.5 MiB           2% of the tracked peak
  cuda:0 outside the step
                  14.9 MiB          tracked requested bytes, not in the step peaks; setup 14.9 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 26.8 MiB, is not setup's)

EVIDENCE  observed
  allocation site step 1 · nccl/nccl-register-peer-array-2mib-block/scenario.py:199 in main
                  9.1 MiB (partial: partial from arming)
                                    2 blocks, most often 8.1 MiB (1 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  1 more recorded entries with --verbose

COVERAGE
  allocation sites measured for 8 steps; of the 8 kept in the record: 7 covered, 1 partial from arming, 0 not covered; 1
  shown, 0 of 16 MiB or more not shown (display limit 3), 7 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture>/rank-0/<host>.413ec5329ef9 --verbose
    machine-readable: memsage report <capture>/rank-0/<host>.413ec5329ef9 --json
    check whether growth continues in a long run (command template): memsage run --torch scenario.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>/rank-0/<host>.413ec5329ef9/training
[...]
preflight: WARN
  Potential leak at include/alloc.h:256 (ncclCuMemMapAndSetAccess): grew 35.8 KiB over 5.081 s (pid 3067152)
  Potential leak at transport/p2p.cc:1418 (p2pProxyRegister): grew 33.6 KiB over 5.081 s (pid 3067152)
  Model bound automatically: Linear and SGD (custom loop).
  [skip] Redundant copies under sharding
      Sharding redundancy could not be decided.
      Checked over 8 steps (2.2 s).
      Not checked: sharding redundancy — not every expected rank reported.
      Not checked: sharding redundancy — the ranks run a model with no recognised distributed wrapper, so replication cannot be confirmed.
      note: Each rank's evidence is in --json.
  [skip] Ranks sharing one GPU
      GPU sharing between ranks could not be decided.
      Checked over 8 steps (2.2 s).
      Not checked: GPU sharing between ranks — not every expected rank reported.
      note: Each rank's evidence is in --json.
  [skip] Requested optimizations that did not run
      No optimization this check can observe was requested.
      Checked over 8 steps (2.2 s).
      Not checked: requested optimizations — not every expected rank reported.
      Not checked: requested optimizations — the model's readable configuration requests no optimization this check can observe.
      note: torch 2.11.0+cu130 was observed, but the check was tested with torch 2.14.
  [warn] GPU memory outside the PyTorch allocator
      rank 0: NCCL-owned device memory grows 4.0 MiB/step on cuda:0 over steps 3-8, as of step 8 (communicator not known for 100% of it).
        allocated at ipcRegisterBuffer (transport/p2p.cc:1210) <- ncclIpcLocalRegisterBuffer (transport/p2p.cc:1263) <- ncclRegisterP2pIpcBuffer (register/sendrecv_reg.cc:41) <- scenario.py:180 in main.<locals>.sendrecv (8.0 MiB live)
        device-wide used change over steps 3-8: 40.0 MiB (cudaMemGetInfo; the whole device, not one owner)
      Also (rank 0): VMM imports accumulate on cuda:0: 134 to 144 validated live over steps 3-8 (imported 956.0 MiB).
      Outside the allocator at step 8, rank 0 cuda:0: NCCL 1.9 GiB (1 communicator in the registry; survival judged), PyTorch other 0.0 MiB, libcublas.so.13 16.3 MiB.
      Where it was allocated:
        NCCL 768.0 MiB in 64 allocations at ncclMemAlloc (allocator.cc:67)
        NCCL 640.0 MiB in 64 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:231) <- p2pRecvProxySetup (transport/p2p.cc:728) <- proxyProgressAsync (proxy.cc:1633)
        NCCL 132.0 MiB in 66 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:231) <- p2pSendProxySetup (transport/p2p.cc:711) <- proxyProgressAsync (proxy.cc:1633)
        NCCL 128.0 MiB in 64 allocations at initChannel (channel.cc:44) <- setupChannel (init.cc:986) <- initTransportsRank (init.cc:1814)
        NCCL 128.0 MiB in 64 allocations at initChannel (channel.cc:48) <- setupChannel (init.cc:986) <- initTransportsRank (init.cc:1814)
        NCCL 128.0 MiB in 64 allocations at initChannel (channel.cc:60) <- setupChannel (init.cc:986) <- initTransportsRank (init.cc:1814)
        NCCL 28.0 MiB in 14 allocations at ipcRegisterBuffer (transport/p2p.cc:1210) <- ncclIpcLocalRegisterBuffer (transport/p2p.cc:1263) <- ncclRegisterP2pIpcBuffer (register/sendrecv_reg.cc:41) [from scenario.py:180 in main.<locals>.sendrecv]
        NCCL 2.0 MiB in 1 allocation at devCommSetup (init.cc:725) <- initTransportsRank (init.cc:1952) <- ncclCommInitRankFunc (init.cc:2196)
        NCCL 2.0 MiB in 1 more allocation elsewhere (see --json)
        libcublas.so.13 8.0 MiB in 1 allocation at libcublas.so.13+0x5b45ee <- libcublas.so.13+0x585c43 <- libcublas.so.13+0x5c38d3
        libcublas.so.13 8.0 MiB in 1 allocation at libcublas.so.13+0x5b45ee <- libcublas.so.13+0x585c43 <- libcublas.so.13+0x5c38d3
        libcublas.so.13 0.3 MiB in 4 more allocations elsewhere (see --json)
      Checked over 8 steps (2.2 s).
      Not checked: GPU memory outside the PyTorch allocator — some step boundaries had no complete, validated ledger snapshot, so the judged steps have gaps.
      Not checked: GPU memory outside the PyTorch allocator — two imports of one shared allocation cannot be linked, so imported bytes may count it twice.
      Not checked: GPU memory outside the PyTorch allocator — not every expected rank reported.
      Not checked: GPU memory outside the PyTorch allocator — a PyTorch allocator segment matched no driver allocation the ledger saw.
      -> Free what the named module allocates each step, or allocate it once and reuse it.
  [skip] Parameters the optimizer never changed
      Whether the optimizers changed their parameters could not be decided.
      Checked over 8 steps (2.2 s).
      Not checked: parameter updates — not every expected rank reported.
      note: Each process's evidence is in --json.
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 8 steps (2.2 s).
      Not checked: GPU memory freed by garbage collection — not every expected rank reported.
      note: MemSage ran a garbage collection at every step boundary of the window (8 in all, 0.60 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>/rank-0/<host>.413ec5329ef9
capture: 1 + 0 processes, 1049.4 MiB peak (root), complete; stopped at --steps 8
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `[warn] GPU memory outside the PyTorch allocator`: `rank 0: NCCL-owned device memory grows 4.0 MiB/step
  on cuda:0 over steps 3-8`.
- `allocated at ipcRegisterBuffer (transport/p2p.cc:1210) <- ncclIpcLocalRegisterBuffer ... <-
  scenario.py:180 in main.<locals>.sendrecv`: the NCCL function and the Python send/recv.
- `NCCL 28.0 MiB in 14 allocations at ipcRegisterBuffer`: 7 steps x 2 buffers x 2 MiB.
- Four `Not checked:` lines: ledger gaps and not every rank reported, so the check's coverage is
  incomplete.

### How MemSage points to the problem

The warning says NCCL's own device memory grows by a fixed 4.0 MiB per step, names the NCCL function
that allocates it, `ipcRegisterBuffer` under `ncclRegisterP2pIpcBuffer`, and the Python send/recv that
triggers it. Seeing 2 MiB blocks appear per newly registered buffer on its first P2P use leads to the
per-registration peer-address array, which is what the issue describes and PR #2576 pools.

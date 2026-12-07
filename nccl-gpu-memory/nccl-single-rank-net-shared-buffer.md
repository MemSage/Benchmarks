# NCCL: a one-rank communicator allocates the 512 MiB NET shared proxy pool

[← nccl-gpu-memory](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | NCCL GPU memory |
| Application | NCCL 2.28.9 (torch 2.11.0+cu130's own nvidia-nccl-cu13 wheel, the issue's pair); fix pair built from NCCL `dev` at `13fec257` and `75cf8f6f` |
| Upstream report | [NVIDIA/nccl#2363](https://github.com/NVIDIA/nccl/issues/2363), open; fixed on `dev` by [`75cf8f6f`](https://github.com/NVIDIA/nccl/commit/75cf8f6f1988fb872a96aab103c5602855754c86) (2026-10-13), in no release as of v2.32.6-1 |
| Fix / control | NCCL at `75cf8f6f`, "init: make single-rank communicators cheap to create"; its parent `13fec257` is a second bug arm one commit away |
| MemSage status | Reported |

### Summary

A one-rank NCCL communicator cannot talk to any other rank, yet NCCL 2.28.9 sets it up like any other:
64 channels and, on the eager-connect path, the NET proxy's shared pool of
64 channels x 16 steps x 512 KiB = 512 MiB of GPU memory. A `dist.new_group([rank])` group is
initialized at its first collective, so the allocation happens in the middle of a running job; in the
issue it crashed a serving process with `Failed to CUDA calloc 536870912 bytes`. With
`NCCL_CUMEM_ENABLE=0`, memory outside PyTorch's allocator at the first collective is 666.0 MiB on 2.28.9
and 770.0 MiB at the fix's parent, against 258.0 MiB with the fix.

### Root cause

In NCCL 2.28.9, communicator setup sends `ncclProxyMsgSharedInit` to the local NET proxy unconditionally
on the eager-connect path. That reaches `sharedNetBuffersInit()` in `src/transport/net.cc`, which does
`ncclCudaCalloc(&state->cudaBuff, nChannels * NCCL_SHARED_STEPS * p2pChunkSize)`. Ring and tree setup
already skip `nRanks == 1`; this path does not. The eager path applies with `NCCL_RUNTIME_CONNECT=0`, or
with `NCCL_CUMEM_ENABLE=0` and wherever cuMem is unsupported. The fix clamps `nChannels` to 1 for
`nRanks == 1` and skips the NET proxy connect, `SharedInit` and the topology XML exchange.

### Reproduction

- The issue's reproducer at world size 1 inside a small training loop: `init_process_group("nccl")`,
  `groups = [dist.new_group([r]) for r in range(world_size)]`, an fp32 `Linear(4096, 4096)` trained with
  SGD for 8 steps with `dist.all_reduce(grad, group=groups[rank])` each step.
- Arms: `bug` (2.28.9 wheel), `parent` (`13fec257`, 2.32.4a5) and `fixed` (`75cf8f6f`); each library is
  identified at run time by the file it is loaded from.
- Settings: `NCCL_CUMEM_ENABLE=0` (primary; the eager path with the issue's allocation) and NCCL's
  defaults.
- Deviations: one GPU and one rank instead of 8 ranks on 8x B300; the eager path is forced with
  `NCCL_CUMEM_ENABLE=0`.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.11.0+cu130, CPython 3.12.7.

### Measured impact

Measured without MemSage, at the first collective on the one-rank group; 3 repeats per arm and setting,
identical bytes. "External" is the process's GPU memory (NVML) minus PyTorch's reserved bytes.

| | Bug (2.28.9) | Parent (`13fec257`) | Fixed (`75cf8f6f`) |
|---|---|---|---|
| `NCCL_CUMEM_ENABLE=0`: external | 666.0 MiB | 770.0 MiB | 258.0 MiB |
| `NCCL_CUMEM_ENABLE=0`: NCCL's `net.cc` allocation | 536,870,912 B (`net.cc:656`) | 536,870,912 B (`net.cc:694`, `sharedNetBuffersInit`) | none |
| `NCCL_CUMEM_ENABLE=0`: collective channels | 64 | 64 | 1 |
| Defaults: external | 542.0 MiB | 646.0 MiB | 268.0 MiB |
| PyTorch reserved / allocated change | 0 / 0 | 0 / 0 | 0 / 0 |

The fix commit alone removes exactly 512.0 MiB with `NCCL_CUMEM_ENABLE=0` (the pool) and 378.0 MiB with
defaults (63 channels' cost). About 258-268 MiB remain in every arm; they are not in NCCL's allocation
log and are not part of the bug. The issue's failure (`Failed to CUDA calloc 536870912 bytes` with
400 MiB free) was observed during triage, not in a recorded run.

### Limitations

- One GPU and one rank; the eager path is forced with `NCCL_CUMEM_ENABLE=0`. With defaults the pool is
  not allocated on this host, only the channel cost.
- `bug` is 2.28.9, while `parent` and `fixed` are 2.32.4a5 builds; only that pair is a one-commit
  comparison.
- The remaining ~258 MiB per process is not explained.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` warns that one NCCL communicator with one rank holds
512.1 MiB of device memory ("one rank has no peer, so its transport buffers are never used"), names
where NCCL allocated 512.0 MiB of it (`sharedNetBuffersInit`, `transport/net.cc:656`) and names the
fix. `memsage run --torch` gave no verdict on this memory: "outside-allocator memory not judged (too
few points)".

### How it was run

With `NCCL_CUMEM_ENABLE=0`, one process. `memsage preflight --torch` on the bug, one launch on
2026-11-22; `memsage run --torch` on the bug, 3 launches the same day on an earlier build (the report
below is the first).

| | |
|---|---|
| MemSage build | development builds |
| Python | CPython 3.12.7 |
| PyTorch | 2.11.0+cu130 |
| NCCL | 2.28.9 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### memsage run report

`memsage run --torch` on the bug, 2026-11-22, first of 3 launches. The full
rendered report.

```text
memsage · torch · overhead not measured   collector 21.1 ms CPU/s, peak RSS 77.2 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       1,494.0 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        146.3 MiB         highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  146.3 MiB         the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   156.0 MiB         allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  146.3 MiB         tracked requested bytes; step 1 in backward; steady 146.3 MiB in backward (steps
                                    2-3), 0 MiB; startup 146.3 MiB in backward
    AUTOGRAD      72.1 MiB          49% of the peak
    PARAMETER     64.0 MiB          44% of the peak
    ACTIVATION    8.1 MiB           6% of the peak
    call site     72.1 MiB          MmBackward0 ← Linear.forward:134 (torch) <- main:148 <- <module>:199; AUTOGRAD; 49%
                                    of the peak; from step 1's startup peak
    call site     64.0 MiB          Linear.__init__:109 (torch) <- main:129 <- <module>:199; PARAMETER; 44% of the peak
    call site     8.1 MiB           Linear.forward:134 (torch) <- main:148 <- <module>:199; ACTIVATION; 6% of the peak
    other sites   2.0 MiB           1% of the peak
  cuda:0 allocator at peak
                  156.0 MiB         reserved; read at the boundary after step 1; allocated 145.3 MiB, active 145.3 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 10.7 MiB: 6.7 MiB
                                    in split blocks, 4.0 MiB other; outside the allocator unavailable (no target process
                                    sample)
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  75.1 MiB          tracked requested bytes, not in the step peaks; setup 75.1 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 146.3 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 17 entries in 2 sequences (matched by order); step 1 -> 2 match
                                    confidence 100.0%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  LEAK CHECK INCONCLUSIVE                                           ║
║     Evidence: no suspect found, but the run ended before a growth  ║
║               window could open                                    ║
╚════════════════════════════════════════════════════════════════════╝
Status: LEAK CHECK INCONCLUSIVE
```

Key lines:

- `NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)` and `cuda:0 outside the
  allocator unavailable (too few points)`: the pool is allocated once, and run mode looks for growth.
- The GPU peak (146.3 MiB) is PyTorch's allocator only; nothing in the report names NCCL.

### memsage preflight report

`memsage preflight --torch` on the bug, 2026-11-22. The full rendered output; a
NumPy import warning from torch is cut (`[...]`).

```text
preflight: recording until the target exits, 5 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
[...]
GPU preflight process-3071634-4e5256f9f012: measured 
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3 shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
    note: coverage assumes memsage's allocator-history settings stayed in place between boundaries
    note: another thread allocating during a snapshot can move a block to the next step
    Step 1 (allocated since the recording started before the first optimizer step, still live at the step-1 optimizer post-hook, process-wide; partial from arming): 80.3 MiB in 8 blocks
      8.1 MiB  2 blocks, most often 8.1 MiB (1 of them)  nccl/nccl-single-rank-net-shared-buffer/scenario.py:148 in main
      20 KiB  4 blocks, most often 4 KiB (3 of them)  nccl/nccl-single-rank-net-shared-buffer/scenario.py:175 in main
      72.1 MiB  2 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 2 (allocated since the step-1 post-hook, still live at the step-2 optimizer post-hook, process-wide; covered): 64.0 MiB in 2 blocks
      4 B  1 × 4 B  nccl/nccl-single-rank-net-shared-buffer/scenario.py:148 in main
      64.0 MiB  1 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 3 (allocated since the step-2 post-hook, still live at the step-3 optimizer post-hook, process-wide; covered): 64.0 MiB in 2 blocks
      4 B  1 × 4 B  nccl/nccl-single-rank-net-shared-buffer/scenario.py:148 in main
      64.0 MiB  1 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Allocation sites, not holders: where the bytes were allocated, not what keeps them alive.
  GPU 0: peak 153,374,728 B; final 152,305,668 B
  4 more step comparisons in analysis.json (analysis.increments)
  Process native aggregate (all devices, not per device): CUDA allocations=63, frees=57, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: not_collected
    Full inventory: <capture>/training/process-3071634-4e5256f9f012/live-storage.json
  Limitation: Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
  Details: <capture>/training/process-3071634-4e5256f9f012/analysis.json
  (reported while the target was still training; the final report is written when it exits)
memsage · torch preflight · snapshot · process-3071634-4e5256f9f012 · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      146.3 MiB         tracked peak 146.3 MiB at step 1 in backward; by category below, from step 1's
                                    startup peak; the peak is the highest bytes at an analysed point on this device;
                                    devices are never summed
    AUTOGRAD      72.1 MiB          49% of the tracked peak
    PARAMETER     64.0 MiB          44% of the tracked peak
    ACTIVATION    8.1 MiB           6% of the tracked peak
    call site     72.1 MiB          MmBackward0 ← Linear.forward:134 (torch) <- main:148 <- <module>:199; AUTOGRAD; 49%
                                    of the tracked peak; from step 1's startup peak
    call site     64.0 MiB          Linear.__init__:109 (torch) <- main:129 <- <module>:199; PARAMETER; 44% of the
                                    tracked peak
    call site     8.1 MiB           Linear.forward:134 (torch) <- main:148 <- <module>:199; ACTIVATION; 6% of the
                                    tracked peak
    other sites   2.0 MiB           1% of the tracked peak
  cuda:0 outside the step
                  75.1 MiB          tracked requested bytes, not in the step peaks; setup 75.1 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 146.3 MiB, is not setup's)

EVIDENCE  observed
  allocation site step 1 · nccl/nccl-single-rank-net-shared-buffer/scenario.py:148 in main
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
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch scenario.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>/training
preflight: WARN
  Model bound automatically: Linear and SGD (custom loop).
  [skip] Requested optimizations that did not run
      No optimization this check can observe was requested.
      Checked over 5 steps (1.3 s).
      Not checked: requested optimizations — the model's readable configuration requests no optimization this check can observe.
      note: torch 2.11.0+cu130 was observed, but the check was tested with torch 2.14.
  [warn] GPU memory outside the PyTorch allocator
      rank 0: 1 NCCL communicator with one rank holds 512.1 MiB of device memory on cuda:0, as of step 5: one rank has no peer, so its transport buffers are never used.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 512.1 MiB (1 communicator in the registry; survival judged), PyTorch other 0.0 MiB, libcublas.so.13 16.3 MiB.
      Where it was allocated:
        NCCL 512.0 MiB in 1 allocation at sharedNetBuffersInit (transport/net.cc:656) <- proxySharedInit (transport/net.cc:706) <- proxyProgressAsync (proxy.cc:1496)
        NCCL 0.1 MiB in 194 more allocations elsewhere (see --json)
        libcublas.so.13 16.0 MiB in 2 allocations at libcublas.so.13+0x5b45ee <- libcublas.so.13+0x585c43 <- libcublas.so.13+0x5c38d3
        libcublas.so.13 0.3 MiB in 4 more allocations elsewhere (see --json)
      Checked over 5 steps (1.3 s).
      -> Use an NCCL release with NVIDIA/nccl 75cf8f6f (one-rank communicators made cheap), or avoid NCCL for one-rank groups: skip their collectives, or create them with backend='gloo'. With NCCL_CUMEM_ENABLE=0 (or wherever cuMem is unavailable) NCCL also allocates its 512 MiB NET proxy pool for them.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (1.3 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.25 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
capture: 1 + 0 processes, 959.8 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `[warn] GPU memory outside the PyTorch allocator`: `rank 0: 1 NCCL communicator with one rank holds
  512.1 MiB of device memory on cuda:0 ...: one rank has no peer, so its transport buffers are never
  used.`
- `NCCL 512.0 MiB in 1 allocation at sharedNetBuffersInit (transport/net.cc:656) <- proxySharedInit`:
  the pool, at the issue's own line (536,935,268 B charged to NCCL in the JSON: the pool plus 63 KiB).
- `-> Use an NCCL release with NVIDIA/nccl 75cf8f6f ..., or avoid NCCL for one-rank groups: skip their
  collectives, or create them with backend='gloo'.`
  No NCCL release has `75cf8f6f` yet (NVIDIA/nccl#2363 is open; checked up to 2.32.7), so the first
  remedy pointed to a release that does not exist. MemSage now leads with the workaround:
  `-> Avoid NCCL for one-rank groups: skip their collectives, or create them with backend='gloo'. No
  NCCL release makes a one-rank communicator cheap yet (NVIDIA/nccl#2363).` The warning itself is
  unchanged.

### How MemSage points to the problem

The warning names the owner (NCCL), the cause in plain terms (a communicator with one rank, which has
no peer), the size (512.1 MiB) and the NCCL function that allocated it, `sharedNetBuffersInit`. Its
remedy lists the fixes a user can act on: skipping collectives on one-rank groups, or creating those
groups with `backend='gloo'`. (The report above, from an earlier MemSage, also named the upstream fix
commit, which no NCCL release contains yet.) None of this memory is in PyTorch's
allocator, and run mode's outside-allocator signal needs more points than this short job gives, so the
run report says nothing about it.

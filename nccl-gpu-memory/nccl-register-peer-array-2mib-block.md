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
(`transport/p2p.cc:1210`), with the Python call site of the send/recv. On the fixed NCCL there is no
NCCL growth; it still reports VMM imports that the workload causes in both arms. The report's coverage
of this check is marked incomplete. `memsage run --torch` gave no verdict on this memory (too few
points).

### How it was run

The bug's `preflight` result is one launch on 2026-11-22; the control's `preflight` and both arms' `run`
are from an earlier build the same day (one launch per arm and mode), at which the bug arm gave the
same warning.

| | |
|---|---|
| MemSage build | 1.0.0 development builds: `5efbc4f3` (bug `preflight`); `d87fda2e` (control `preflight`, `run`); `495fd287` (first recorded run) |
| Python | CPython 3.12.7 |
| PyTorch | 2.11.0+cu130 |
| NCCL | 2.32.3 at `3e46c089`; control with PR #2576's patch on the same tree |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB; two ranks on one GPU |

### What MemSage reported on the bug

Rank 0, the report's headline and its "GPU memory outside the PyTorch allocator" check. Two
`Potential leak` lines (about 35 KiB of host memory in NCCL) before the checks are not shown.

```text
preflight: WARN
  [warn] GPU memory outside the PyTorch allocator
      rank 0: NCCL-owned device memory grows 4.0 MiB/step on cuda:0 over steps 3-8, as of step 8 (communicator not known for 100% of it).
        allocated at ipcRegisterBuffer (transport/p2p.cc:1210) <- ncclIpcLocalRegisterBuffer (transport/p2p.cc:1263) <- ncclRegisterP2pIpcBuffer (register/sendrecv_reg.cc:41) <- nccl-register-peer-array-2mib-block/scenario.py:180 in main.<locals>.sendrecv (8.0 MiB live)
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
        NCCL 28.0 MiB in 14 allocations at ipcRegisterBuffer (transport/p2p.cc:1210) <- ncclIpcLocalRegisterBuffer (transport/p2p.cc:1263) <- ncclRegisterP2pIpcBuffer (register/sendrecv_reg.cc:41) [from nccl-register-peer-array-2mib-block/scenario.py:180 in main.<locals>.sendrecv]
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
```

The 28.0 MiB in 14 blocks at `ipcRegisterBuffer` is exactly 7 steps x 2 buffers x 2 MiB; in the first
recorded run that day (build `495fd287`), the ledger's NCCL bytes at step 8 differed between the arms by
29,360,128 B (28 MiB, 14 blocks) on both ranks.

### How MemSage points to the problem

The warning says NCCL's own device memory grows by a fixed 4.0 MiB per step, names the NCCL function
that allocates it, `ipcRegisterBuffer` under `ncclRegisterP2pIpcBuffer`, and the Python send/recv that
triggers it. Seeing 2 MiB blocks appear per newly registered buffer on its first P2P use leads to the
per-registration peer-address array, which is what the issue describes and PR #2576 pools.

### Control

`preflight --torch` on PR #2576's NCCL: no NCCL growth (the growth rule was evaluated and did not fire
on either rank). Still reported: VMM imports accumulate (134 to 144), which the workload causes in both
arms (each step's first send/recv of new buffers imports the peer's 12 MiB buffers), and a
`Potential leak` line about 36 KiB of NCCL host memory. `run --torch`: no verdict on this memory.

### What the report does and does not say

- It reports the growth, its rate, its NCCL site and the Python call, but not that the blocks hold a
  16-byte array or that no kernel reads it.
- Its coverage is incomplete: the four "Not checked" lines above.
- The control's report is not empty: the VMM-import warning (a property of the workload) remains.
- `run` mode does not judge this memory: its growth windows need at least 30 s, longer than this job.
- One launch per arm and mode.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-22 | none | K = 8 and 64, 3 launches each, per arm, without MemSage | 12/12 as expected |
| 2026-11-22 | `495fd287` | `preflight --torch` and `run --torch`, 1 per arm | bug: 4.0 MiB/step NCCL growth warning on both ranks; control: VMM-import warning only; `run` `NO SUSTAINED GROWTH` both |
| 2026-11-22 | `d87fda2e` | `preflight --torch`, 1 per arm | bug: NCCL growth warning with the `ipcRegisterBuffer` site; control: no NCCL growth, VMM-import warning |
| 2026-11-22 | `d87fda2e` | `run --torch`, 1 per arm | no verdict on this memory (too few points) |
| 2026-11-22 | `5efbc4f3` | `preflight --torch`, bug x1 | warns, as quoted above |

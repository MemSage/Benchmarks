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
to NCCL on each rank, and names 512.0 MiB of it in 1 allocation at `sharedNetBuffersInit`
(`transport/net.cc:694`). On the fixed NCCL it charges 768.1 MiB and has no `sharedNetBuffersInit` row:
the difference is exactly the pool. It gives no warning about this memory, because one run does not
show that the pool is unused; that is established by comparing with the fix. `memsage run --torch` gave
no verdict on this memory (too few points).

### How it was run

With `NCCL_RUNTIME_CONNECT=0 NCCL_CUMEM_ENABLE=0`. The bug's `preflight` result is one launch on
2026-11-22; the control's `preflight` and both arms' `run` (3 launches per arm, 2 ranks per launch) are
from an earlier build the same day. A first recorded run that day, on a third build, gave the per-rank
NCCL charges of both arms over 3 launches each.

| | |
|---|---|
| MemSage build | 1.0.0 development builds: `5efbc4f3` (bug `preflight`); `d87fda2e` (control `preflight`, `run`); `495fd287` (first recorded run) |
| Python | CPython 3.12.7 |
| PyTorch | 2.11.0+cu130 |
| NCCL | 2.32.3 at `3e46c089`; control with PR #2547's patch on the same tree |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB; two ranks on one GPU |

### What MemSage reported on the bug

Both ranks. The `WARN` headline is from another check, "Ranks sharing one GPU", which the case sets up
on purpose; the memory check is `[info]`.

```text
preflight: WARN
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
```

Per rank, the NCCL charge is 1,342,281,832 B (1,280.1 MiB).

### How MemSage points to the problem

The report shows that 1.3 GiB per rank sits outside PyTorch's allocator, charges it to NCCL, and lists
a single 512.0 MiB allocation at `sharedNetBuffersInit` in `transport/net.cc`: NCCL's NET proxy pool. A
user who sees a NET pool on a single-node job, where every connection is P2P, has the lead to the eager
connect path's unconditional `SharedInit` call, which PR #2547 removes. The report does not itself say
the pool is unused.

### Control

`preflight --torch` on PR #2547's NCCL: NCCL 768.1 MiB (805,410,920 B) per rank, no
`sharedNetBuffersInit` row. Its `[warn]` for "Ranks sharing one GPU" appears in both arms. `run --torch`:
no verdict on this memory, as on the bug.

### What the report does and does not say

- It charges the memory to NCCL and names the pool's allocation site and size.
- It gives no warning about the pool; the waste is established by the difference with the fix
  (exactly 536,870,912 B per rank).
- The `WARN` headline is from the GPU-sharing check, not from this memory.
- Ledger coverage was marked incomplete.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-22 | none | 18 launches without MemSage (3 settings x 2 arms x 3) | 18/18 as expected, identical bytes |
| 2026-11-22 | `495fd287` | `preflight --torch`, 3 per arm (2 ranks each) | bug: NCCL 1,342,281,832 B per rank; control: 805,410,920 B; difference exactly the pool |
| 2026-11-22 | `d87fda2e` | `preflight --torch`, control | 768.1 MiB, no `sharedNetBuffersInit` row |
| 2026-11-22 | `d87fda2e` | `run --torch`, 3 per arm | no verdict on this memory (too few points) |
| 2026-11-22 | `5efbc4f3` | `preflight --torch`, bug x1 | as quoted above |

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
allocator to NCCL, 640.0 MiB of it in 64 receive blocks at `ncclP2pAllocateShareableBuffer`
(`transport/p2p.cc:231`). On the fixed NCCL it charges 900.0 MiB, with 384.0 MiB at the same function:
exactly 256 MiB apart, the LL128 slices. It gives no warning, because one run does not show that the
slices are unusable; that is established by comparing with the fix. `memsage run --torch` gave no
verdict on this memory (too few points).

### How it was run

With `NCCL_PROTO=^LL128`, `memsage preflight --torch --steps 5`. The bug's result is one launch on
2026-11-22; the control's `preflight` and both arms' `run` (one launch per arm and mode) are from an
earlier build the same day.

| | |
|---|---|
| MemSage build | 1.0.0 development builds: `5efbc4f3` (bug `preflight`); `d87fda2e` (control `preflight`, `run`); `495fd287` (first recorded run) |
| Python | CPython 3.12.7 |
| PyTorch | 2.11.0+cu130 |
| NCCL | 2.32.3 at `3e46c089`; control with PR #2559's patch on the same tree |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB; two ranks on one GPU |

### What MemSage reported on the bug

Rank 0, the report's headline and its "GPU memory outside the PyTorch allocator" check:

```text
preflight: no findings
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
```

Per rank, the NCCL charge is 1,156.0 MiB (1,212,153,856 B).

### How MemSage points to the problem

The report lists NCCL's memory by allocation site, and the largest row is the receive blocks: 640.0 MiB
in 64 allocations at `ncclP2pAllocateShareableBuffer` under `p2pRecvProxySetup`, 10 MiB per channel. A
user who knows the job excludes LL128 can see from that block size that each receive block still
carries an LL128 slice, which is the issue's arithmetic (4 MiB x channels) and what PR #2559 removes.
The report does not itself say which protocols a communicator can select.

### Control

`preflight --torch` on PR #2559's NCCL: NCCL 900.0 MiB (943,718,400 B) per rank, 384.0 MiB at the same
function (`p2pRecvProxySetup`; `p2p.cc:233` in the patched tree): exactly 256 MiB below the bug. In the
first recorded run, the peer memory imported over cuMem VMM was 768 MiB (bug) against 512 MiB (fixed).
`run --torch`: `NO SUSTAINED GROWTH`, no verdict on this memory, as on the bug.

### What the report does and does not say

- It charges the memory to NCCL and gives the receive-block site and size; the 256 MiB per rank
  shows as the difference with the fix.
- It gives no warning: the blocks are allocated once and the check warns on growth.
- Ledger coverage was marked incomplete, and "not every rank reported" in this launch.
- `run` mode: its growth windows need at least 30 s; the job lasts about 17 s.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-22 | none | 18 launches without MemSage (3 arms x 2 settings x 3) | 18/18 as expected, identical |
| 2026-11-22 | `495fd287` | `preflight` and `run`, 1 per arm | NCCL 1,156.0 against 900.0 MiB per rank; `run` `NO SUSTAINED GROWTH` |
| 2026-11-22 | `d87fda2e` | `preflight` and `run`, 1 per arm | control: 900.0 MiB, 384.0 MiB at the receive-block site; `run` no verdict |
| 2026-11-22 | `5efbc4f3` | `preflight --torch`, bug x1 | as quoted above |

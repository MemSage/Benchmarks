# NCCL: send/recv connections allocate an LL128 buffer their kernels never use

[← nccl-gpu-memory](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | NCCL GPU memory |
| Application | NCCL 2.32.3 at `3e46c089` (`master`), built from source |
| Upstream report | [NVIDIA/nccl#2540](https://github.com/NVIDIA/nccl/issues/2540), open |
| Fix / control | [PR #2546](https://github.com/NVIDIA/nccl/pull/2546), open (one commit, `7cf22ca4`, on `3e46c089`) |
| MemSage status | Reported |

### Summary

Each P2P connection has one receive block with LL, LL128 and Simple slices. The send/recv kernel uses
only LL and Simple, so a connection that exists for `ncclSend`/`ncclRecv` never touches its LL128 slice,
yet NCCL 2.32.3 allocates it: 4 MiB of every receive block (10 MiB instead of 6 MiB in P2P write mode,
6 MiB instead of 2 MiB in read mode). With two ranks on one GPU, the first exchange adds 24 MiB per rank
to NCCL's memory against 16 MiB with the fix. The issue's example, all-to-all on 8 H100s with 32
channels per peer, comes to 896 MiB of LL128 slices per GPU (a calculation, not measured here).

### Root cause

`p2pRecvSetup` (`src/transport/p2p.cc:490-495`) sizes every receive block for all three protocols: a
4,096 B header, LL 524,288 B, LL128 4,915,200 B and Simple 4,194,304 B in write mode, rounded up to
2 MiB: 10 MiB. A send/recv connection can only run LL or Simple. PR #2546 decides
`noLL128 = (graph == NULL && connIndex == 1)` in `p2pSendSetup`/`p2pRecvSetup`, publishes it to the
peer, and skips the slice; `NCCL_P2P_SENDRECV_LL128_BUFFERS=1` restores the old layout.

### Reproduction

- Two ranks of one communicator, both on one GPU (`NCCL_MULTI_RANK_GPU_ENABLE=1`). Each of 8 steps is a
  local training step (a `Linear(512, 512)` with SGD) and one `batch_isend_irecv` of 16 MiB each way; no
  collective runs, so every connection is a send/recv one (2 channels per peer).
- Variants: `bug` (`3e46c089`), `fixed` (the PR) and `fixed-restored` (the fixed build with
  `NCCL_P2P_SENDRECV_LL128_BUFFERS=1`). Settings: P2P write (primary) and read
  (`NCCL_P2P_READ_ENABLE=1`).
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.11.0+cu130, CPython 3.12.7.

### Measured impact

Measured without MemSage; 18 of 18 launches as expected, identical in every repeat and on both ranks.

| Setting | Variant | P2P buffers per rank | `ncclCommMemStats` at the first exchange | NVML external |
|---|---|---|---|---|
| write | bug | 2, 2, 10, 10 MiB | +24 MiB | +110 MiB |
| write | fixed | 2, 2, 6, 6 MiB | +16 MiB | +102 MiB |
| write | fixed-restored | 2, 2, 10, 10 MiB | +24 MiB | +110 MiB |
| read | bug | 6, 6, 6, 6 MiB | +24 MiB | +110 MiB |
| read | fixed | 2, 2, 6, 6 MiB | +16 MiB | +102 MiB |
| read | fixed-restored | 6, 6, 6, 6 MiB | +24 MiB | +110 MiB |

The difference, 8 MiB per rank, is exactly the two LL128 slices; the communicator holds 388 MiB from
init in every variant. The `fixed-restored` rows show the drop comes from the patch's layout decision.

### Limitations

- Two ranks on one GPU, one peer each, two channels per peer; the issue's 896 MiB example cannot be
  run on this host.
- The fix is an open PR; collective connections (#2548) are a separate case.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` charges 412.0 MiB per rank of GPU memory outside PyTorch's
allocator to NCCL, 20.0 MiB of it in 2 receive blocks at `ncclP2pAllocateShareableBuffer`
(`transport/p2p.cc:231`). On the fixed NCCL it charges 404.0 MiB, 12.0 MiB at the same function:
exactly 8 MiB apart, the two LL128 slices. It gives no warning, because one run does not show that the
slices are unused; that is established by comparing with the fix. `memsage run --torch` was not run:
these blocks are allocated once.

### How it was run

P2P write mode, `memsage preflight --torch`. The bug's result is one launch on 2026-11-22; the
control's (one launch) is from an earlier build the same day.

| | |
|---|---|
| MemSage build | 1.0.0 development builds: `5efbc4f3` (bug); `d87fda2e` (control); `495fd287` (first recorded run) |
| Python | CPython 3.12.7 |
| PyTorch | 2.11.0+cu130 |
| NCCL | 2.32.3 at `3e46c089`; control with PR #2546's patch on the same tree |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB; two ranks on one GPU |

### What MemSage reported on the bug

Rank 0, the report's headline and its "GPU memory outside the PyTorch allocator" check:

```text
preflight: no findings
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 5 (rank 0): NCCL 412.0 MiB, libcublas.so.13 16.3 MiB; not growing.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 412.0 MiB (1 communicator in the registry; survival judged), PyTorch other 0.0 MiB, libcublas.so.13 16.3 MiB.
      Where it was allocated:
        NCCL 128.0 MiB in 64 allocations at initChannel (channel.cc:44) <- setupChannel (init.cc:986) <- initTransportsRank (init.cc:1814)
        NCCL 128.0 MiB in 64 allocations at initChannel (channel.cc:48) <- setupChannel (init.cc:986) <- initTransportsRank (init.cc:1814)
        NCCL 128.0 MiB in 64 allocations at initChannel (channel.cc:60) <- setupChannel (init.cc:986) <- initTransportsRank (init.cc:1814)
        NCCL 20.0 MiB in 2 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:231) <- p2pRecvProxySetup (transport/p2p.cc:728) <- proxyProgressAsync (proxy.cc:1633)
        NCCL 4.0 MiB in 2 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:231) <- p2pSendProxySetup (transport/p2p.cc:711) <- proxyProgressAsync (proxy.cc:1633)
        NCCL 2.0 MiB in 1 allocation at devCommSetup (init.cc:725) <- initTransportsRank (init.cc:1952) <- ncclCommInitRankFunc (init.cc:2196)
        NCCL 2.0 MiB in 1 allocation at devCommSetup (init.cc:727) <- initTransportsRank (init.cc:1952) <- ncclCommInitRankFunc (init.cc:2196)
        libcublas.so.13 8.0 MiB in 1 allocation at libcublas.so.13+0x5b45ee <- libcublas.so.13+0x585c43 <- libcublas.so.13+0x5c38d3
        libcublas.so.13 8.0 MiB in 1 allocation at libcublas.so.13+0x5b45ee <- libcublas.so.13+0x585c43 <- libcublas.so.13+0x5c38d3
        libcublas.so.13 0.3 MiB in 4 more allocations elsewhere (see --json)
      Checked over 5 steps (2.2 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
      note: rank 0: 4 VMM imported objects stayed open over the window on cuda:0 (long-lived sharing keeps its handles)
```

Per rank, 412.0 MiB (432,013,312 B): the communicator's 388 MiB plus 24 MiB, the same as
`ncclCommMemStats`.

### How MemSage points to the problem

The report breaks NCCL's memory down by allocation site and shows the send/recv receive blocks at
`p2pRecvProxySetup` as 10 MiB each (20.0 MiB in 2), against 2 MiB for the send blocks. For a job that
only runs send/recv, whose kernels use LL and Simple, a 10 MiB receive block is the LL128-sized layout;
that leads to the per-protocol sizing in `p2pRecvSetup` that PR #2546 changes. The report does not
itself say which slices a kernel can use.

### Control

`preflight --torch` on PR #2546's NCCL: NCCL 404.0 MiB (423,624,704 B) per rank, 12.0 MiB at the same
receive-block function (`p2p.cc:233` in the patched tree; from the control's JSON): exactly 8 MiB below
the bug.

### What the report does and does not say

- It counts NCCL's memory exactly and gives the receive-block site and size.
- It gives no warning: the blocks are allocated once and the check warns on growth.
- Ledger coverage was marked incomplete.
- At this scale the waste is 8 MiB per rank; the case does not measure the issue's larger example.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-22 | none | 18 launches without MemSage (3 variants x 2 settings x 3) | 18/18 as expected, identical |
| 2026-11-22 | `495fd287` | `preflight --torch`, 1 per variant, both ranks | NCCL 412.0 against 404.0 MiB per rank |
| 2026-11-22 | `d87fda2e` | `preflight --torch`, control | 404.0 MiB, 12.0 MiB at the receive-block site |
| 2026-11-22 | `5efbc4f3` | `preflight --torch`, bug x1 | as quoted above |

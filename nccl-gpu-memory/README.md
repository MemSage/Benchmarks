# NCCL GPU memory

GPU memory NCCL allocates through the CUDA driver, outside PyTorch's caching allocator. MemSage charges it to NCCL and names the NCCL function and line.

5 cases, each reproduced with its fixed control and reported by MemSage. Each file first analyses the problem, then gives MemSage's report.

[All results](../README.md)

| Application | Case | Problem | Upstream | What MemSage reported |
|---|---|---|---|---|
| NCCL | [nccl-collective-unused-ll128-buffer](nccl-collective-unused-ll128-buffer.md) | With `NCCL_PROTO=^LL128` every collective receive block still holds its LL128 slice: 1,394.0 MiB outside the allocator per rank against 1,138.0 MiB with the fix (256 MiB). | [NVIDIA/nccl#2548](https://github.com/NVIDIA/nccl/issues/2548) (open), [PR #2559](https://github.com/NVIDIA/nccl/pull/2559) (open) | `preflight --torch`: 1,156.0 MiB charged to NCCL per rank, 640.0 MiB in 64 receive blocks at `ncclP2pAllocateShareableBuffer`; no warning |
| NCCL | [nccl-eager-net-pool-single-node](nccl-eager-net-pool-single-node.md) | On the eager connect path every rank allocates the 512 MiB NET pool although no single-node connection uses NET: 1,518.0 MiB outside the allocator per rank against 1,006.0 MiB with the fix. | [NVIDIA/nccl PR #2547](https://github.com/NVIDIA/nccl/pull/2547) (open) | `preflight --torch`: 1,280.1 MiB charged to NCCL per rank, 512.0 MiB at `sharedNetBuffersInit` (`net.cc:694`); no warning |
| NCCL | [nccl-register-peer-array-2mib-block](nccl-register-peer-array-2mib-block.md) | Each registered buffer's first P2P use allocates a 2 MiB device block for a 16-byte peer-address array: +128.0 MiB per rank with 64 buffers, 0 with the fix. | [NVIDIA/nccl#2565](https://github.com/NVIDIA/nccl/issues/2565) (open), [PR #2576](https://github.com/NVIDIA/nccl/pull/2576) (open) | `preflight --torch`: warns NCCL device memory grows 4.0 MiB/step, at `ipcRegisterBuffer` (`p2p.cc:1210`) |
| NCCL | [nccl-sendrecv-unused-ll128-buffer](nccl-sendrecv-unused-ll128-buffer.md) | Send/recv receive blocks hold an LL128 slice their kernels never use: +24 MiB per rank at the first exchange against +16 MiB with the fix. | [NVIDIA/nccl#2540](https://github.com/NVIDIA/nccl/issues/2540) (open), [PR #2546](https://github.com/NVIDIA/nccl/pull/2546) (open) | `preflight --torch`: 412.0 MiB charged to NCCL per rank, 20.0 MiB in 2 receive blocks at `ncclP2pAllocateShareableBuffer`; no warning |
| NCCL | [nccl-single-rank-net-shared-buffer](nccl-single-rank-net-shared-buffer.md) | A one-rank communicator allocates NCCL's 512 MiB NET shared pool at its first collective: 770.0 MiB outside the allocator at the fix's parent against 258.0 MiB with the fix. | [NVIDIA/nccl#2363](https://github.com/NVIDIA/nccl/issues/2363) (open; fixed on `dev` by `75cf8f6f`) | `preflight --torch`: warns a one-rank NCCL communicator holds 512.1 MiB, at `sharedNetBuffersInit` (`net.cc:656`) |

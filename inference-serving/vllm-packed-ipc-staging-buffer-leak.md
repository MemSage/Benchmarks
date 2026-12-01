# vLLM: packed IPC weight transfer strands the producer's staging buffer

[← inference-serving](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Inference servers |
| Application | vLLM 0.27.1, PyTorch 2.13.0+cu130 |
| Upstream report | [vllm-project/vllm#51258](https://github.com/vllm-project/vllm/issues/51258) (fixed) |
| Fix / control | [PR #51259](https://github.com/vllm-project/vllm/pull/51259) (merged 2026-08-11, `f37dff22`; not in v0.27.1, in v0.28.0), its diff applied to 0.27.1 so the fix is the only difference |
| MemSage status | Reported |

### Summary

vLLM's packed IPC weight transfer exports a staging buffer once, but the
consumer rebuilds and releases it for every chunk, so Torch's CUDA IPC
refcount for it goes negative and the producer never reclaims the buffer. One
256 MiB staging buffer stays allocated on the producer per transfer: 10,240 MiB
after 40 transfers on vLLM 0.27.1, none with PR #51259. RL loops that sync
weights every step leak one buffer per step until the colocated engine runs
out of memory.

### Root cause

`packed_ipc_producer` (`vllm/distributed/weight_transfer/packed_tensor.py`)
calls `reduce_tensor` once per staging buffer and sends the same rebuild
arguments with every chunk. `packed_ipc_consumer` rebuilds a tensor from them
and releases it on every chunk. Torch's CUDA IPC refcount expects one
rebuild-and-release per export, so a multi-chunk transfer drives the shared
counter to 1 - n_chunks, and `torch.cuda.ipc_collect()` on the producer never
frees the buffer. Nothing in the producer's Python code holds it; Torch's IPC
cache does, because of a counter in another process. The fix imports each
export once on the consumer (`PackedBufferImporter`) and closes it when the
weight update finishes.

### Reproduction

- vLLM's own `packed_ipc_producer` and `packed_ipc_consumer` on one GPU, without
  an engine or model: 1,024 MiB of synthetic fp16 weights (32 tensors of 32 MiB)
  and a 256 MiB staging buffer, so 4 chunks per transfer.
- A spawned consumer process receives each chunk as
  `IPCWeightTransferEngine.receive_weights` does (fixed arm: one
  `PackedBufferImporter` per transfer, as the fix's `ipc_engine` does).
- After each transfer the producer runs `gc.collect()` and
  `torch.cuda.ipc_collect()` and records `memory_allocated()` above the
  baseline.
- 3 transfers per arm without MemSage; 40 transfers 4 s apart (about 190 s)
  under MemSage.
- Deviations: no trainer or `LLM` engine (the leaking code is the same as on
  the engine's weight-transfer path); RTX PRO 4500 Blackwell (32 GB) and torch
  2.13 instead of the reporter's H100 and torch 2.11. Python 3.12.

### Measured impact

Recorded 2026-11-28.

| Arm | Transfers | Producer `memory_allocated` above baseline after each transfer |
|---|---:|---|
| Bug (0.27.1) | 3 | 256, 512, 768 MiB |
| Bug (0.27.1), under MemSage | 40 | 256 MiB more after each, 10,240 MiB after the last |
| Fixed (0.27.1 + PR #51259) | 3 | 0, 0, 0 MiB |

`memory_reserved` grows with it on the bug arm (1,280 to 11,264 MiB over the
40 transfers) and stays at 1,280 MiB on the fixed arm.

### Limitations

- The workload drives the producer and consumer functions directly.
- One GPU, one buffer size; the fixed arm was run with 3 transfers only.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` reports `POTENTIAL LEAK` of GPU
memory in the producer at `packed_tensor.py:322 packed_ipc_producer`, the
allocation of the staging buffer that is never reclaimed (8,704.0 MiB in 34
blocks of 256 MiB not freed in its window). It names the site, not why the
buffer survives (the negative IPC refcount in the consumer). No control was
run under MemSage.

### How it was run

`memsage preflight --torch --seconds 600` around the case's workload (40
transfers, about 190 s), bug arm only; the program exited 0.

- 2026-11-29, MemSage build `3869a5e0`, one launch.
- 2026-11-28, `c350b9e7`'s Python over a native build of `0c1c08c7`: the same
  verdict; also 3-transfer runs of `preflight --torch` and `run --torch` on
  `0c1c08c7`.

| | |
|---|---|
| MemSage build | `3869a5e0` |
| Python | 3.12 |
| PyTorch | 2.13.0+cu130 |
| vLLM | 0.27.1 |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### What MemSage reported on the bug

On `3869a5e0` (2026-11-29): `preflight: POTENTIAL LEAK`:

```text
Potential leak of GPU memory at vllm/distributed/weight_transfer/packed_tensor.py:322 packed_ipc_producer: CUDA allocation floor growth opened over windows 3-11; latest recorded rate 50.4 MiB/s
```

- Not freed: 8,704.0 MiB (34 blocks of 256 MiB), allocated in the last 180 s;
  the workload's own reading was 10,240 MiB (40 x 256 MiB) above baseline, and
  the first transfers' buffers fall outside MemSage's window.
- The consumer: no GPU growth over 38 time windows (190 s) (2026-11-28 run).
- The `/dev/shm` check also listed `cuda.shm.*` (80 KiB), the file Torch's CUDA
  IPC uses for its shared counters, left because buffers were still shared when
  the producer exited (2026-11-28 runs).

### How MemSage points to the problem

A user sees a `POTENTIAL LEAK` of GPU memory in the producer process at `packed_tensor.py:322 packed_ipc_producer`, growing at about 50 MiB/s across weight transfers, in 256 MiB blocks. That names the packed-IPC staging buffer as memory the producer allocates per transfer and never gets back, although nothing in the producer's Python code keeps it. The report does not say why; checking how the consumer imports and releases the exported buffer leads to the per-chunk rebuild-and-release that drives Torch's CUDA IPC refcount negative, and to PR #51259's fix of importing each export once per transfer.

### Control

Not run under MemSage. The PR #51259 arm was run only without MemSage.

### What the report does and does not say

- It names the producer's allocation site and the growth rate per transfer.
- It does not say why the buffer is not freed: the cause is a refcount in
  another process, which the report does not connect to.
- A 3-transfer (15 s) run was too short: `preflight` gave no verdict ("too few
  windows"), and `run --torch` made no GPU growth judgment (no optimizer step,
  step marker or backward pass), recording the buffers only as live memory at
  the end.
- In the 2026-11-28 launch the program's root process ended with SIGSEGV after
  printing its summary; the cause was not investigated (the 2026-11-29 run exited 0).

### Verification record

| Date | MemSage build | Mode | Launches | Outcome |
|---|---|---|---:|---|
| 2026-11-29 | `3869a5e0` | `preflight --torch`, 40 transfers | 1 (bug) | `POTENTIAL LEAK` at `packed_tensor.py:322` |
| 2026-11-28 | `c350b9e7` Python / `0c1c08c7` native | `preflight --torch`, 40 transfers | 2 (bug) | same (50.4 and 50.5 MiB/s) |
| 2026-11-28 | `0c1c08c7` | `preflight --torch`, 3 transfers | 1 (bug) | no verdict, too few windows |
| 2026-11-28 | `0c1c08c7` | `run --torch`, 3 transfers | 1 (bug) | no GPU growth judgment |

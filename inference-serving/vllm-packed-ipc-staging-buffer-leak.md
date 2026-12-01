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
buffer survives (the negative IPC refcount in the consumer). `memsage run
--torch`, on a short run, made no GPU growth judgment: the workload has no
training step.

### How it was run

Both modes ran the case's `packed_ipc.py` (producer and consumer processes, a
256 MiB staging buffer per transfer), bug arm only.

- `memsage run --torch`: 2026-11-28, MemSage build `0c1c08c7`, 5 transfers (about 15 s).
- `memsage preflight --torch --seconds 600`: 2026-11-29, MemSage build `3869a5e0`, 40 transfers (about 190 s); the program exited 0.

| | |
|---|---|
| MemSage build | `0c1c08c7` (run), `3869a5e0` (preflight) |
| Python | 3.12 |
| PyTorch | 2.13.0+cu130 |
| vLLM | 0.27.1 |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### memsage run report

`memsage run --torch` on build `0c1c08c7`, 2026-11-28, 5 transfers; the report
printed at exit, in full.

```text
memsage · torch · overhead not measured   collector 16.1 ms CPU/s, peak RSS 83.5 MiB
────────────────────────────────────────────────────────────────────────────
NOT EVALUATED  in python (pid 303877), below
CUDA growth not evaluated: no optimizer step, step marker or backward pass was seen

CPU MEMORY
  host peak       1,080.4 MiB       highest resident memory of the training process
  /dev/shm        0.2 MiB           8 files this job maps or holds (6 unlinked, size unknown); mount 0% of 62,919.3 MiB
                                    used; file_system fallback detected

GPU MEMORY
  allocator peak  2,304.0 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   2,304.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  2,304.0 MiB       tracked requested bytes, not in the step peaks; setup 2,304.0 MiB; at its end
                                    reading, 1,024.0 MiB of reserved memory gained while it was open was not allocated
                                    (1,024.0 MiB free cache; reserved 0 MiB -> 2,304.0 MiB, live back to 1,280.0 MiB):
                                    held by the allocator, not by the program

PROCESS  python (pid 303877)
NOT EVALUATED
CUDA growth not evaluated: no optimizer step, step marker or backward pass was seen

GPU MEMORY
  allocator peak  256.0 MiB         the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   256.0 MiB         allocator-reserved bytes, whole run; not added to allocated
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  256.0 MiB         tracked requested bytes, not in the step peaks; setup 256.0 MiB; at its end reading,
                                    256.0 MiB of reserved memory gained while it was open was not allocated (256.0 MiB
                                    free cache; reserved 0 MiB -> 256.0 MiB, live back to 0 MiB): held by the allocator,
                                    not by the program

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <output>
    machine-readable: memsage report --json <output>
    verify with a bounded diagnostic run (command template): memsage preflight --torch packed_ipc.py <same arguments>
```

Key lines:

- `NOT EVALUATED ... no optimizer step, step marker or backward pass was seen`: `run --torch` judges GPU growth per training step, and this workload has none.
- `cuda:0 outside the step  2,304.0 MiB ... live back to 1,280.0 MiB`: 1,280 MiB (5 x 256 MiB) is still allocated at the end, the workload's own `stranded_mib_after_last`, but it is shown only as live memory, not as a finding.

### memsage preflight report

`memsage preflight --torch --seconds 600` on build `3869a5e0`, 2026-11-29:
the launch's output from the first process report on. Cut: the workload's
per-transfer lines and the interim per-process summaries before them.

```text
memsage · torch preflight · snapshot · process-561399-ea70a255e498 · overhead not measured
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH
CUDA allocation floor growth opened over windows 3-11; latest recorded rate 50.4 MiB/s

IMPACT
  growth          50.4 MiB/s        CUDA allocation floor, 10 s windows 3-11, R² 1.00; latest recorded rate
  not freed       8,704.0 MiB       allocated in the last 180 s, not freed for 5 s or more
  collections     40                covered collections observed while it grew (full collections, automatic and
                                    explicit)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      11,264.0 MiB      peak categories unavailable (no tracked peak on this device); the peak is the
                                    highest bytes at an analysed point on this device; devices are never summed
  cuda:0 outside the step
                  11,264.0 MiB      tracked requested bytes, not in the step peaks; setup 11,264.0 MiB

EVIDENCE  observed
  allocation site vllm/distributed/weight_transfer/packed_tensor.py:322 packed_ipc_producer
                  8,704.0 MiB       34 blocks

COVERAGE
  No training step was seen, so no step changes or allocation sites
  GPU peak and allocation sites recorded
  step changes need at least two analyzer snapshots

NEXT
  → inspect the capture's detail
    memsage report <output> --verbose
    machine-readable: memsage report <output> --json
    check whether growth continues in a long run (command template): memsage run --torch packed_ipc.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
memsage · torch preflight · snapshot · process-561808-d9caa7b71662 · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

IMPACT
  GPU growth      none seen         39 time windows watched (195 s)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      256.0 MiB         peak categories unavailable (no tracked peak on this device); the peak is the
                                    highest bytes at an analysed point on this device; devices are never summed
  cuda:0 outside the step
                  256.0 MiB         tracked requested bytes, not in the step peaks; setup 256.0 MiB; at its end reading,
                                    256.0 MiB of reserved memory gained while it was open was not allocated (256.0 MiB
                                    free cache; reserved 0 MiB -> 256.0 MiB, live back to 0 MiB): held by the allocator,
                                    not by the program

COVERAGE
  No training step was seen, so no step changes or allocation sites
  step changes need at least two analyzer snapshots

NEXT
  → inspect the capture's detail
    memsage report <output> --verbose
    machine-readable: memsage report <output> --json
    check whether growth continues in a long run (command template): memsage run --torch packed_ipc.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
No PyTorch GPU use seen in 1 process that never imported torch (process-561807-774edbd3c94b): its section is in each <capture>/report.txt, memsage report --verbose and --json.
Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <output>/training
preflight: POTENTIAL LEAK
  Potential leak of GPU memory at vllm/distributed/weight_transfer/packed_tensor.py:322 packed_ipc_producer: CUDA allocation floor growth opened over windows 3-11; latest recorded rate 50.4 MiB/s (pid 561399)
preflight advisory reports: <output>
capture: 1 + 2 processes, 111.7 MiB peak (root), complete
c10 CPU and pinned allocations are also present in the host stream
/dev/shm: 1 file(s), 0.1 MiB, appeared during this run and remain after it exited; no mapper found among the processes that could be read (104 could not be read)
  /dev/shm/cuda.shm.3e9.890f7.1  0.1 MiB  owner uid 1001 (the target's)
```

Key lines:

- `preflight: POTENTIAL LEAK` / `Potential leak of GPU memory at vllm/distributed/weight_transfer/packed_tensor.py:322 packed_ipc_producer ... 50.4 MiB/s (pid 561399)`: the producer.
- `not freed       8,704.0 MiB` and `allocation site ... packed_tensor.py:322 packed_ipc_producer  8,704.0 MiB  34 blocks`: 34 staging buffers of 256 MiB. The workload counted 10,240 MiB (40 x 256 MiB); the first transfers fall before MemSage's 180 s window.
- `process-561808 ... GPU growth      none seen  39 time windows watched (195 s)`: the consumer does not grow; it is the producer that keeps the buffers.
- `/dev/shm/cuda.shm.3e9.890f7.1  0.1 MiB`: the file Torch's CUDA IPC uses for its shared refcounts, left because buffers were still shared when the producer exited.

### How MemSage points to the problem

A user sees a `POTENTIAL LEAK` of GPU memory in the producer process at `packed_tensor.py:322 packed_ipc_producer`, growing at about 50 MiB/s across weight transfers, in 256 MiB blocks, while the consumer does not grow. That names the packed-IPC staging buffer as memory the producer allocates per transfer and never gets back, although nothing in the producer's Python code keeps it. The report does not say why; checking how the consumer imports and releases the exported buffer leads to the per-chunk rebuild-and-release that drives Torch's CUDA IPC refcount negative, and to PR #51259's fix of importing each export once per transfer.

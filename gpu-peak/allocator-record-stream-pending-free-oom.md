# PyTorch: the CUDA caching allocator raises OOM while a fitting block waits on a `record_stream` event

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130, Triton 3.8.0 (issue reported on 2.12.0) |
| Upstream report | [pytorch/pytorch#189504](https://github.com/pytorch/pytorch/issues/189504), open; fix [PR #191302](https://github.com/pytorch/pytorch/pull/191302) open, not merged (checked 2026-11-09) |
| Fix / control | The same sequence with the side stream synchronized before the request, so the free has completed |
| MemSage status | Reported |

### Summary

On an allocation failure the caching allocator searches its pool once and then only retries
`cudaMalloc`. Releasing cached blocks first waits for pending stream events, which returns a block
freed with `record_stream` to the pool, but the pool is not searched again. If that block's segment is
pinned by another live block and there is no room for a fresh segment, the call raises
`torch.cuda.OutOfMemoryError` with a fitting free block in the pool, after blocking for the whole
event wait; the identical request retried at once succeeds. In this workload 8 of 8 requests fail
(each after blocking 1.70-1.71 s), 0 in the control, at the same 1,228.0 MiB peak.

### Root cause

In `DeviceCachingAllocator::malloc`, after the first pool search fails, `release_cached_blocks()`
calls `synchronize_and_free_events`, which completes the pending `record_stream` free and returns the
1 GiB block to the pool. The allocator then retries only `cudaMalloc` instead of searching the pool
again, so the request fails although a fitting block is now free.

### Reproduction

- The upstream sequence: one segment holding [100 MiB live pin | 1 GiB block] (allocate 1,228 MiB,
  free it, carve the pin and the block out of the cached segment), the block's free made to pend on a
  side stream (`torch.cuda._sleep` on the stream, `record_stream`, `del`), then a 1 GiB request.
- Repeated in each of 8 steps of a tiny SGD training step (a 256 x 256 weight), with a 2 s side-stream
  sleep.
- Bug: request while the free is pending. Control: `side.synchronize()` before the request.
- Deviations: the process is capped with `torch.cuda.set_per_process_memory_fraction` (the 1,228 MiB
  segment plus 512 MiB) instead of filling the device (both take the same allocator path in triage:
  5/5 OOMs with the cap, 3/3 with a filled device); 8 steps with a 2 s sleep instead of one request
  with a 4 s sleep; torch 2.14.1 on an RTX PRO 4500 (32 GB) instead of 2.12.0 on an RTX 4070 Ti
  SUPER (16 GiB).
- Runtime: CPython 3.12.15, torch 2.14.1+cu130, triton 3.8.0.

### Measured impact

Without MemSage, identical in every launch:

| | bug | control |
|---|---|---|
| peak allocated | 1,287,651,328 B (1,228.0 MiB) | 1,287,651,328 B (1,228.0 MiB) |
| peak reserved | 1,289,748,480 B (1,230.0 MiB) | same |
| OOMs caught / allocator `num_ooms` | 8 / 8 | 0 / 0 |
| each identical retry succeeds | 8 of 8 | (none needed) |
| time each failing call blocked | 1.70-1.71 s | |

### Limitations

- One sequence, one host, one torch version; the device is capped by the per-process memory fraction
  rather than filled.
- The control is a timing change, not the unmerged fix.
- Timings are approximate (shared machine).

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported all 8 OOMs, one per failed request, as the workload
makes them. For the last one it reported "fitting freed block not reused: supported": a 1,024.0 MiB
block freed on the request's stream and pool, not reused. The peak, 1,228.0 MiB, is in setup at
step 1, outside the training step, all of it at the request's line.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25. The control was not rerun.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

Earlier record (2026-11-10): `memsage run --torch`, MemSage build `95c86a8d` (1.0.0), stock build with
MemScope analysis, driver 615.71.09.

### What MemSage reported on the bug

2026-11-25:

- 8 CUDA OOMs, one per failed request; the program survived them and exited 0.
- For the last OOM: "fitting freed block not reused: supported", a 1,024.0 MiB block freed on the
  request's stream and pool, not reused.
- GPU peak 1,228.0 MiB, in setup at step 1, all of it at the request's line,
  `run.<locals>.alloc:42`.

2026-11-10 (earlier build), consistent in 3/3 launches: 8 OOMs in MemSage's OOM observer and 8 in the
allocator's own counter; the OOM request 1,024.0 MiB; 164.2 MiB live at the OOM; right after the OOM
1,230.0 MiB reserved with 1,166.0 MiB cached free. On that build the `OOM causes` verdict was
`incomplete` and the report read `pending free 0 MiB` at the OOM.

### How MemSage points to the problem

The report shows eight OOMs that the program survived, each for 1 GiB, and states that a fitting 1,024.0 MiB block freed on the same stream and pool was not reused. An OOM with a fitting free block in the pool points away from the model and at the caching allocator's reuse path. A user who then looks at how that block was freed (with `record_stream`) finds the pending event, and synchronizing the side stream before the request, or the upstream allocator fix, removes the OOMs.

### Control

Not rerun on 2026-11-25. In the 2026-11-10 record the control (side stream synchronized first) had
0 OOMs in both counts and a peak equal to its workload's, 1,228.0 MiB, 3/3 launches.

### What the report does and does not say

- It counts every OOM exactly, names the 1 GiB request and, on the newer build, states that a fitting
  freed block on the same stream and pool was not reused, which points at the allocator, not the model.
- As recorded, it does not mention `record_stream`, the side stream or the event wait that made the
  free pending.
- Because the process is capped by a memory fraction, it cannot check the per-process limit, and it
  reports a large device-free figure at the OOM (30,563.8 MiB on the earlier build).
- The OOM is reported as "step 9" on the earlier build, one past the last optimizer step, because the
  request follows step 8's `optimizer.step()`.

### Verification record

| Date | Mode | Launches | Outcome |
|---|---|---|---|
| 2026-11-25 | `memsage run --torch`, bug | 1 | 8 OOMs; fitting freed block not reused: supported |
| 2026-11-10 | no MemSage, bug and control | 3 + 3 | 6/6 reproduced, identical bytes and OOM counts |
| 2026-11-10 | `memsage run --torch`, bug | 3 | 8 of 8 OOMs recorded, 3/3, capture complete |
| 2026-11-10 | `memsage run --torch`, control | 3 | 0 OOMs recorded, 3/3, capture complete |

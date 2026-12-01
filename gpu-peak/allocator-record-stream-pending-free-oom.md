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
makes them. For the last one it reported "fitting freed block not reused supported": a 1,024.0 MiB
block freed on the request's stream and pool, not reused. The peak, 1,228.0 MiB, is in setup at
step 1, outside the training step, all of it at the request's line.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch` on the bug program, one launch, 2026-11-25, MemSage build `30fe9325`. The
text below is `memsage report` on that capture.

```text
memsage · torch · overhead not measured   collector 13.8 ms CPU/s, peak RSS 78.7 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)
No sustained CUDA growth over steps 3-8

IMPACT
  CUDA OOM        8                 observed 8 times; last recorded: request 1,024.0 MiB, free 30,479.9 MiB, device 0,
                                    after step 8; the target continued and exited 0

CPU MEMORY
  host peak       1,480.8 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        1,228.0 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  1,228.0 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   1,230.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  1,189.0 MiB       tracked requested bytes; step 1 in backward; steady 1,189.5 MiB in backward (steps
                                    2-3), -0.5 MiB; startup 1,189.0 MiB in backward; batches during step 1 unknown (no
                                    batch from a DataLoader was seen); the highest tracked peak was in setup at step 1,
                                    1,228.0 MiB, outside the training step
  cuda:0 allocator at peak
                  1,230.0 MiB       reserved; read at the boundary after step 1; allocated 1,188.5 MiB, active 1,188.5
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 41.5 MiB:
                                    41.5 MiB in split blocks, 0 MiB other; outside the PyTorch allocator ~394.0 MiB
                                    (target-process NVML, sampled 0.0 s later)
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  1,228.0 MiB       tracked requested bytes, not in the step peaks; setup 1,228.0 MiB (until the first
                                    training signal; includes step 1's forward)
    TEMPORARY     1,228.0 MiB       100% of setup's peak
    call site     1,228.0 MiB       run.<locals>.alloc:42 <- run:46 <- run:71; TEMPORARY; 100% of setup's peak; from
                                    step 1's startup record (setup's peak)
  GPU peak baseline
                  built             built at step 2: 17 entries in 2 sequences (matched by order); step 1 -> 2 match
                                    confidence 100.0%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)
  batches before the OOM
                  unavailable       last fetched: unknown (no batch from a DataLoader was seen)
  cuda:0 OOM request
                  1,024.0 MiB       step 9, forward, stream 0; segment request 1,024.0 MiB
  live at the OOM 164.2 MiB         tracked requested bytes, a lower bound; device free 30,479.9 MiB; pending free 0 MiB
                                    (observed since attach)
  OOM causes      supported         over the limit unavailable (allowed limit not verified for this torch); larger than
                                    steady not established (live 164.2 MiB, 0.138x the steady forward peak 1,188.8 MiB);
                                    retained growth not supported (retained 0 MiB vs 1,024.2 MiB in the baseline's
                                    forward, threshold +119.0 MiB); fitting freed block not reused supported (1 free(s)
                                    of the request's stream and pool since the thread's last allocation, 1,024.0 MiB;
                                    largest 1,024.0 MiB, request 1,024.0 MiB: the allocator had a fitting freed block
                                    and did not reuse it)
  allocator after the OOM
                  1,230.0 MiB       reserved, read when the OOM was drained (context only: unwinding may already have
                                    freed memory); active 64.0 MiB, cached free 1,166.0 MiB (split 1,164.0 MiB)
  events before the OOM
                  190               the device's last allocator events; largest allocation 1,228.0 MiB in forward

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `CUDA OOM 8 observed 8 times; last recorded: request 1,024.0 MiB, free 30,479.9 MiB ...; the target
  continued and exited 0`: eight survived OOMs with almost the whole device free.
- `OOM causes supported ... fitting freed block not reused supported (1 free(s) of the request's stream
  and pool ..., 1,024.0 MiB ...: the allocator had a fitting freed block and did not reuse it)`: the
  cause is in the caching allocator's reuse path, not in the model's size.
- `retained growth not supported` and `larger than steady not established`: the other causes are
  ruled out or not shown.
- `call site 1,228.0 MiB run.<locals>.alloc:42 ...; 100% of setup's peak`: the peak is the request's
  own line, in setup.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report shows eight OOMs that the program survived, each for 1 GiB, and states that a fitting
1,024.0 MiB block freed on the same stream and pool was not reused. An OOM with a fitting free block in
the pool points away from the model and at the caching allocator's reuse path. A user who then looks
at how that block was freed (with `record_stream`) finds the pending event, and synchronizing the side
stream before the request, or the upstream allocator fix, removes the OOMs.

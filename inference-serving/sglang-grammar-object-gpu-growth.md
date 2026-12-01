# SGLang: grammar-guided requests keep batch results in reference cycles

[← inference-serving](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Inference servers |
| Application | SGLang 0.5.4.post1, PyTorch 2.8.0 (cu128), xgrammar, flashinfer 0.5.3 |
| Upstream report | [sgl-project/sglang#19410](https://github.com/sgl-project/sglang/issues/19410) (closed by a bot as inactive); proposed fix [PR #19412](https://github.com/sgl-project/sglang/pull/19412) closed unmerged |
| Fix / control | [PR #20697](https://github.com/sgl-project/sglang/pull/20697) (merged 2026-03-23 as `999bad5a`, first in v0.5.10rc0; it fixes [#20640](https://github.com/sgl-project/sglang/issues/20640) and does not mention #19410), applied to 0.5.4.post1; also its single cycle-cutting line alone |
| MemSage status | Reported |

### Summary

With overlap scheduling, every grammar-guided batch in SGLang 0.5.4.post1
leaves its batch result in a reference cycle. Cycles that survive into the
oldest GC generation wait for a full collection, and none ran between requests
100 and 1,000. GPU memory grows by about 0.36 to 0.38 MiB per grammar-guided
request (321.5 and 345.6 MiB over 900 requests) and is flat for plain
requests. PR #20697 (0.2 and 0.3 MiB) and its one line that cuts the cycle
(0.3 MiB) stop it; the issue's own PR #19412 does not.

### Root cause

In `tp_worker.py`, overlap scheduling stores a closure in
`batch_result.delay_sample_func`, and the closure refers to `batch_result`: one
reference cycle per grammar batch. What the cycles hold is mostly
`ForwardBatch.out_cache_loc` (370 and 389 MiB at the end of the two bug runs),
the batch's KV slots: a view into the pool's whole free-slot tensor (about 3.6 MB
here, allocated at `allocator.py:164 TokenToKVPoolAllocator.free`), so a few
bytes of indices keep the whole tensor. Logits are about 8 MiB and
`vocab_mask` 5 MiB.

PR #20697's line `batch_result.delay_sample_func = None` breaks the cycle and
alone is enough. Its other two lines alone were not (270 MiB with only
`next_token_logits` cleared, 231 MiB with only `vocab_mask` cleared, vs 295 MiB
unpatched, one 750-request triage launch each).

Is this #19410's bug? Same version and request shape grow here and the fix for
#20640 stops it; that the reporter's growth had this cause is inferred. The
reporter saw 6-10 MiB per request on four L20Y GPUs with `--tp 4`; since each
held tensor is as long as the pool's free list, the rate should scale with the
KV pool (inferred: 0.8 MiB/request at `--mem-fraction-static 0.4` in triage).

### Reproduction

- Each launch: a fresh server, Qwen2.5-0.5B-Instruct, `--mem-fraction-static
  0.2`, xgrammar, one GPU; 1,000 sequential requests with the issue's prompt and
  `structural_tag`, 30 tokens each.
- Measure: the scheduler's `torch.cuda.memory_allocated()` from request 100 to
  1,000, then one `gc.collect()` and a count of self-cycles.
- Arms: bug; PR #20697; plain (unconstrained) requests on the bug; the single
  cycle-cutting line; PR #19412's final diff. Two launches per arm.
- Differences from the report: smaller model, one GPU, torch 2.8.0 instead of
  2.6.0, flashinfer 0.5.3 (the pinned 0.4.1 needs a build dependency no longer
  on PyPI).
- Hardware: one RTX PRO 4500 Blackwell (32 GB).

### Measured impact

Recorded 2026-11-23, without MemSage; all 10 launches as expected, no request
errors.

| Arm | Growth, requests 100 to 1,000 | Self-cycles at the end | Freed by one `gc.collect()` |
|---|---|---|---|
| Bug | 321.5, 345.6 MiB | 266, 283 | 386.8, 406.2 MiB |
| PR #20697 | 0.2, 0.3 MiB | 0 | 0.0 |
| Plain requests | 0.3, -0.3 MiB | 0 | 0.0 |
| Cycle-cut line only | 0.3, 0.3 MiB | 0 | 0.0 |
| PR #19412 | 373.7, 358.9 MiB | 287, 284 | 440.9, 415.5 MiB |

### Limitations

- The growth is bounded by the next full collection; no out-of-memory was provoked.
- Only `structural_tag` requests were recorded, not `json_schema` or `regex`.
- The reporter's four-GPU setup was not run.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` reports `POTENTIAL LEAK` of GPU
memory at `allocator.py:164`, names the closure
`TpModelWorker.forward_batch_generation.sample_batch_func` (via
`forward_batch.out_cache_loc`) as a holder, and shows that one garbage
collection freed 613.5 MiB, which points at the reference cycle. `memsage run`
reports `PERSISTENT GROWTH` at `allocator.py:164 TokenToKVPoolAllocator.free`:
the memory's allocation site, not the cycle.

### How it was run

Both modes wrapped the real `python -m sglang.launch_server` with the case's
flags and grammar-guided (`structural_tag`) requests; buggy program only.

- `memsage run --no-live`: 2026-11-27, MemSage build `0c1c08c7`, 2,000 requests, 0 errors. The driver ended the server with SIGKILL, which is why the report's headline reads `KILLED`.
- `memsage preflight --torch --seconds 420`: 2026-11-29, MemSage build `3869a5e0`, 420 requests.

| | |
|---|---|
| MemSage build | `0c1c08c7` (run), `3869a5e0` (preflight) |
| Python | 3.12.8 |
| PyTorch | 2.8.0+cu128 |
| SGLang | 0.5.4.post1 |
| Model | Qwen2.5-0.5B-Instruct, one GPU |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### memsage run report

`memsage run --no-live` on build `0c1c08c7`, 2026-11-27 (no `--torch`); the
`memsage report` rendering of the capture, in full.

```text
memsage · run · overhead not measured   collector 56.5 ms CPU/s, peak RSS 65.6 MiB
────────────────────────────────────────────────────────────────────────────
KILLED  no OOM kill counted in cgroup:/user.slice/user-1001.slice/session-6.scope during the last binding
The target was killed by SIGKILL

CPU MEMORY
  host peak       50,747.7 MiB      highest sampled cgroup usage across the run (every process in it); latest cgroup
                                    /user.slice/user-1001.slice/session-6.scope, now 45,443.6 MiB; no cgroup limit
                                    recorded
  /dev/shm        31.5 MiB          17 files this job maps or holds (16 unlinked, size unknown); mount 0% of 62,919.3
                                    MiB used

WINDOWS
  windows         5 opened          2 deferred
  results         4 retained        0 evicted
  window 1        host_growth       sites ok
  window 2        host_growth       sites ok
  window 3        host_growth       holders ok, sites ok
  window 4        host_growth       no result
  window 5        host_growth       no result
  window 3 site 1 1.8 MiB           all_reduce
                                    (torch/distributed/distributed_c10d.py:2924) <-
                                    _exception_logger.<locals>.wrapper
                                    (torch/distributed/c10d_logger.py:81) (estimated from samples)
  window 3 site 2 1.0 MiB           GrammarMatcher.__init__
                                    (xgrammar/matcher.py:217) <- XGrammarGrammar.copy
                                    (sglang/srt/constrained/xgrammar_backend.py:118)
  window 3 site 3 0.3 MiB           _call_with_frames_removed (<frozen importlib._bootstrap>:488) <-
                                    ExtensionFileLoader.exec_module (<frozen importlib._bootstrap_external>:1301)
  window 3 site 4 0.3 MiB           SchedulerOutputProcessorMixin.process_batch_result_decode
                                    (sglang/srt/managers/scheduler_output_processor_mixin.py:266) <-
                                    Scheduler.process_batch_result
                                    (sglang/srt/managers/scheduler.py:2014)
  window 3 site 5 0.3 MiB           alloc_for_decode
                                    (sglang/srt/mem_cache/common.py:455) <-
                                    ScheduleBatch.prepare_for_decode
                                    (sglang/srt/managers/schedule_batch.py:1554) (estimated from samples)

BIG ALLOCATIONS
  threshold       16.0 MiB          6 native processes reported
  pid 82141       peak 0 MiB        nvidia-smi; nothing surviving at exit; 0 finished
  pid 82495       peak 0 MiB        file; nothing surviving at exit; 0 finished
  pid 82609       peak 0 MiB        <venv>/lib/py…; nothing surviving at exit; 0 finished
  pid 82611       peak 0 MiB        <venv>/lib/py…; nothing surviving at exit; 0 finished
  pid 82613       peak 0 MiB        ninja; nothing surviving at exit; 0 finished
  pid 82668       peak 0 MiB        ninja; nothing surviving at exit; 0 finished
  no report       0 processes       killed, ended by _exit(), statically linked, or started without the preload; 8
                                    observed processes not checked

PROCESSES
  root            pid 82060         killed by signal 9
  joined          7 processes       7 lost
  forks           at least 72 not captured
                                    forked children of joined processes, which are not observed
  unconnected     72 processes      descendants that never joined (forked children, non-Python processes), sampled from
                                    /proc; peak RSS together 30,014.4 MiB

PROCESS  python (pid 82185)
PERSISTENT GROWTH  evidence covers an observed prefix through step unavailable
CUDA allocation floor growth opened over windows 3-11; latest recorded rate 4.7 MiB/s

IMPACT
  growth          4.7 MiB/s         CUDA allocation floor, 10 s windows 3-11, R² 1.00; latest recorded rate
  not freed       519.9 MiB         allocated in the last 110 s, not freed for 5 s or more (estimated from samples)
  collections     15                covered collections observed while it grew (full collections, automatic and
                                    explicit)

GPU MEMORY
  allocator peak  8,229.8 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   8,430.0 MiB       allocator-reserved bytes, whole run; not added to allocated

EVIDENCE  observed
  allocation site srt/mem_cache/allocator.py:164 TokenToKVPoolAllocator.free
                  510.3 MiB         158 blocks
  2 more recorded entries with --verbose; only the top recorded sites are kept

NEXT
  → inspect the host and process detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
```

Key lines:

- `PROCESS  python (pid 82185)` / `PERSISTENT GROWTH`: the scheduler's CUDA allocation floor grows at 4.7 MiB/s over windows 3-11 (R² 1.00).
- `allocation site srt/mem_cache/allocator.py:164 TokenToKVPoolAllocator.free`, 510.3 MiB in 158 blocks: the line that allocates the free-slot tensor `out_cache_loc` is a view of. It names the memory, not the cycle that keeps it.
- `KILLED ... SIGKILL` is the driver stopping the server after the load, not the bug.

### memsage preflight report

`memsage preflight --torch --seconds 420` on build `3869a5e0`, 2026-11-29: the
verdict lines and the scheduler's section. Cut: the sections of the six other
processes (each `UNAVAILABLE` or without GPU findings), the process table and
the per-process host analyses.

```text
preflight: POTENTIAL LEAK
  Potential leak at include/alloc.h:134 (ncclResult_t ncclCallocDebug<ncclGroupJob>(ncclGroupJob**, unsigned long, char const*, int)): grew 988.6 KiB over 126.132 s, before 210.263 s idle (pid 516122)
  Potential leak of GPU memory at srt/mem_cache/allocator.py:164 TokenToKVPoolAllocator.free: CUDA allocation floor growth opened over windows 5-13; latest recorded rate 4.7 MiB/s (pid 516122)

[...]

memsage · torch preflight · snapshot · process-516122-0fd620f7f4a3 · overhead not measured
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH
CUDA allocation floor growth opened over windows 5-13; latest recorded rate 4.7 MiB/s

IMPACT
  growth          4.7 MiB/s         CUDA allocation floor, 10 s windows 5-13, R² 1.00; latest recorded rate
  not freed       131.3 MiB         allocated in the last 335 s, not freed for 5 s or more (estimated from samples)
  freed by a gc   613.5 MiB         GPU memory one garbage collection freed, 585.9 MiB of it allocated at
                                    srt/mem_cache/allocator.py:164 TokenToKVPoolAllocator.free; allocated memory 8,099.9
                                    MiB -> 7,486.4 MiB, at knobs.py:70 <lambda>

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  cuda:0 outside the step
                  8,108.6 MiB       tracked requested bytes, not in the step peaks; setup 8,108.6 MiB

EVIDENCE  observed
  allocation site srt/mem_cache/allocator.py:164 TokenToKVPoolAllocator.free
                  125.0 MiB         37 blocks
  holder          sglang.srt.managers.tp_worker.TpModelWorker.forward_batch_generation.sample_batch_func.forward_batch.out_cache_loc
                  106.9 MiB         closure; reaches 31 of 32 inspected of 51 surviving blocks
                                    53 distinct containers share this name; not watched
  4 more recorded entries with --verbose; only the top recorded sites are kept

COVERAGE
  No GPU training capture (segmented_spool_uncertified)
  step changes unavailable (unavailable: segmented_spool_uncertified)
  allocation sites partial (allocator_history_ownership_unverified)
  allocator history may still be on in this process (memsage could not verify it was its own to turn off)
  allocation sites measured for 0 steps; of the 0 kept in the record: 0 covered, 0 partial from arming, 0 not covered; 0
  shown, 0 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.

[...]
```

Key lines:

- `Potential leak of GPU memory at srt/mem_cache/allocator.py:164 TokenToKVPoolAllocator.free ... (pid 516122)`: the scheduler's GPU growth, at the free-slot allocation.
- `freed by a gc   613.5 MiB ... 585.9 MiB of it allocated at srt/mem_cache/allocator.py:164`: the memory is released by a garbage collection, so it is kept by a reference cycle.
- `holder ... sample_batch_func.forward_batch.out_cache_loc`, 106.9 MiB, a closure reaching 31 of 32 inspected blocks: the delayed-sampling closure that forms the cycle. `53 distinct containers share this name; not watched`: it is read from inspected blocks, not a proven path to all of the growth.
- The `ncclCallocDebug` line (988.6 KiB) is unrelated to this bug.

### How MemSage points to the problem

A user sees GPU growth at `allocator.py:164 TokenToKVPoolAllocator.free` held by the closure `TpModelWorker.forward_batch_generation.sample_batch_func` (via `forward_batch.out_cache_loc`), and that one garbage collection frees most of it. Memory that a collection frees, held by a closure, points to a reference cycle through that closure: the delayed-sampling function stored on the batch result. That leads to the fix of clearing `batch_result.delay_sample_func` after use, the one line of PR #20697 that alone stops the growth. `memsage run` alone gives only the allocation line.

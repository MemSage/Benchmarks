# SGLang: Qwen3-VL image requests keep finished requests' `pixel_values` on the GPU until CUDA OOM

[← inference-serving](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Inference servers |
| Application | SGLang 0.5.5.post3 (the docker tag named in the upstream thread), PyTorch 2.8.0 (cu128), sgl-kernel 0.3.17.post1, flashinfer 0.5.2, transformers 4.57.1, xgrammar 0.1.25 |
| Upstream report | [sgl-project/sglang#13940](https://github.com/sgl-project/sglang/issues/13940) (closed by the bot on 2026-02-02 without a root cause for TP=1) |
| Fix / control | [PR #17324](https://github.com/sgl-project/sglang/pull/17324) "Delete mm.feature after decode phase" (merged 2026-02-25 as `c0fdfd4`, first in v0.5.10rc0; not linked from the issue), backported as one hunk to 0.5.5.post3. Also tested: forcing `gc.collect()` every second, and the thread's CUDA IPC mitigation [PR #14123](https://github.com/sgl-project/sglang/pull/14123) |
| MemSage status | Reported |

### Summary

With Qwen3-VL image requests at TP=1, SGLang 0.5.5.post3 moves each image's
`pixel_values` to the GPU and never clears it. Finished requests are only
reachable from reference cycles, so their GPU tensors stay allocated until
Python's cyclic GC happens to collect them. After one wave of 96 image
requests about 3.1 GiB stays allocated in the scheduler, and the next wave hits
CUDA OOM (2 of 2 runs). With the PR #17324 backport, or with `gc.collect()`
every second, all 6 waves finish and the retained memory is 0.1 to 0.7 GiB.

### Root cause

`ScheduleBatch.prepare_for_extend` (`managers/schedule_batch.py`, line 1413 in
0.5.5.post3) does

```python
mm_item.feature = pixel_values.to(self.device, non_blocking=True)
```

and nothing clears `mm_item.feature` when the request finishes. The finished
`Req` and its `MultimodalInputs` are only reachable from reference cycles, so
the GPU tensors live until a cyclic GC collection old enough to include them.
One wave of large images is about 2.8 GiB of fp32 `pixel_values`; it survives
into the next wave, whose vision-encoder activations then exceed the 30%
headroom left by `--mem-fraction-static 0.7`. PR #17324 sets
`mm_item.feature = None` when a request finishes decoding; its description gives
the same cause (GC is not timely). Which cycle keeps the `Req` alive was not
identified.

### Reproduction

- Model: `Qwen/Qwen3-VL-2B-Instruct` in bf16 (not the reported 8B-FP8, so it
  fits a 32 GB GPU), TP=1, `--mem-fraction-static 0.7`. Weights take 4.3 GB and
  the KV pool fills the rest of the static fraction, leaving 8.7 GB for
  activations: the same headroom regime as the report.
- Images: 256 generated JPEGs (smooth random content, sides 256 to 2048 px,
  seed 0) instead of Unsplash Lite, giving 64 to 4,096 image tokens.
- Load: 6 waves x 96 requests, 64 client threads, 6 s idle between waves (the
  report sent 1,000 images in one stream). Requests follow the reporter's
  shape: system prompt, one image, JSON-schema `response_format`,
  `temperature=0`; `max_completion_tokens` 128 instead of 512.
- Measurement: per-process PyTorch caching-allocator counters once per second
  and `nvidia-smi` every 0.5 s; retained = scheduler allocated bytes at an idle
  point minus its idle-0 value.
- Variants: bug; PR #17324 backport; bug with `gc.collect()` every second; CUDA
  IPC transport without and with PR #14123.
- The TP>1 + CUDA IPC recycling failure that PR #14123 addresses needs two GPUs
  and was not reproduced.
- Hardware: one RTX PRO 4500 Blackwell (32 GB, 31.46 GiB usable), driver CUDA 13.4.

### Measured impact

Recorded 2026-11-11, without MemSage. MiB, settled at the end of the idle after
each wave.

| Variant | Waves completed | Scheduler retained after wave 0 | Max retained over waves | Peak scheduler (nvidia-smi) |
|---|---|---:|---:|---:|
| Bug, round 1 | 1 of 6, OOM in wave 1 (68 of 96 failed) | 3,108 | n/a | 30,882 |
| Bug, round 2 | 1 of 6, OOM in wave 1 (68 of 96 failed) | 3,095 | n/a | 30,668 |
| PR #17324 backport | 6 of 6, 0 errors | 258 | 690 | 29,094 |
| `gc.collect()` every 1 s | 6 of 6, 0 errors | 233 | 241 | 28,836 |
| CUDA IPC, pre-#14123 | 1 of 6, OOM in wave 1 (76 failed) | 3,073 | n/a | 28,870 |
| CUDA IPC + #14123 | 1 of 6, OOM in wave 1 (96 failed) | 3,498 | n/a | 28,494 |

The fp32 `pixel_values` of wave 0's 96 images, computed with the model's
`smart_resize`, total 2,791 MiB; the bug run retains 3,095 MiB. The OOM is
raised in the vision tower during a chunked prefill with "28.53 GiB is
allocated by PyTorch, 476.96 MiB is reserved but unallocated": live tensors,
not fragmentation.

### Limitations

- Only TP=1; the IPC rows show only that #14123 does not prevent the TP=1 OOM.
- The control is a one-hunk backport of #17324 to 0.5.5.post3, not v0.5.10.
- 2 bug runs and 1 run of each control, all with the same image set and seed.
  The OOM depends on one wave's `pixel_values` plus the next wave's activations
  exceeding about 8.7 GB.
- The reference cycle that holds the finished `Req` was not identified.

## Part 2: MemSage report

### Verdict

**Reported.** Both modes name the leaking line on the buggy program.
`memsage preflight --torch` reports `POTENTIAL LEAK` of GPU memory, and the
scheduler's section reads `PERSISTENT GROWTH` at `schedule_batch.py:1413
ScheduleBatch.prepare_for_extend`, the line that moves `pixel_values` to the
GPU (5,862.2 MiB not freed). `memsage run` reports `PERSISTENT GROWTH` at the
same line (3,587.6 MiB in 117 blocks) and records the CUDA OOM. Neither names
the holder (the reference cycle).

### How it was run

Both modes wrapped the SGLang server launch of the case's `workload.py`.
MemSage needs about 100 s of load for a growth verdict, so the MemSage runs
used waves of 24 requests (24 concurrent, 3 s idle) instead of the case's
6 x 96.

- `memsage run`: 2026-11-27, 24 waves; the server ended by SIGKILL after the CUDA OOM (the report's `KILLED`).
- `memsage preflight --torch --seconds 420`: 2026-11-29, until the 420 s limit; all 24 requests failed in every wave from wave 10 on (the server's CUDA OOM).

| | |
|---|---|
| Python | 3.12 |
| PyTorch | 2.8.0+cu128 |
| SGLang | 0.5.5.post3 |
| Model | Qwen3-VL-2B-Instruct (bf16), TP=1 |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### memsage run report

`memsage run`, 2026-11-27 (no `--torch`); the
`memsage report` rendering of the capture. Cut: 15 of the 16 listed
big-allocation processes (each `peak 0 MiB`). The scheduler is pid 79632.

```text
memsage · run · overhead not measured   collector 58.1 ms CPU/s, peak RSS 69.2 MiB
────────────────────────────────────────────────────────────────────────────
KILLED  no OOM kill counted in cgroup:/user.slice/user-1001.slice/session-6.scope during the last binding
The target was killed by SIGKILL

CPU MEMORY
  host peak       52,550.8 MiB      highest sampled cgroup usage across the run (every process in it); latest cgroup
                                    /user.slice/user-1001.slice/session-6.scope, now 44,381.8 MiB; no cgroup limit
                                    recorded
  /dev/shm        31.5 MiB          22 files this job maps or holds (21 unlinked, size unknown); mount 0% of 62,919.3
                                    MiB used

WINDOWS
  windows         6 opened          4 deferred
  results         7 retained        0 evicted
  window 1        host_growth       sites ok
  window 2        host_high_water   sites ok
  window 3        host_growth       holders ok, sites ok
  window 4        host_growth       holders ok, sites ok
  window 5        host_growth       sites ok
  window 6        host_growth       no result
  window 5 site 1 142.8 MiB         no Python frames (a thread without the GIL); native:
                                    libzmq-2f02442c.so.5.2.5+0x3d8e9 <- libzmq-2f02442c.so.5.2.5+0x8458b <-
                                    libzmq-2f02442c.so.5.2.5+0x8476c <- libzmq-2f02442c.so.5.2.5+0x74f62
  window 5 site 2 3.1 MiB           GrammarMatcher.fill_next_token_bitmask
                                    (xgrammar/matcher.py:320) <-
                                    XGrammarGrammar.fill_vocab_mask
                                    (sglang/srt/constrained/xgrammar_backend.py:100) (estimated from
                                    samples)
  window 5 site 3 0.3 MiB           SchedulerOutputProcessorMixin.process_batch_result_decode
                                    (sglang/
                                    srt/managers/scheduler_output_processor_mixin.py:298) <-
                                    Scheduler.process_batch_result
                                    (sglang/srt/managers/scheduler.py:2135)
  window 5 site 4 0.3 MiB           GrammarMatcher.accept_token
                                    (xgrammar/matcher.py:258) <-
                                    XGrammarGrammar.accept_token
                                    (sglang/srt/constrained/xgrammar_backend.py:76) (estimated from
                                    samples)
  window 5 site 5 0.3 MiB           Conv3d._conv_forward
                                    (torch/nn/modules/conv.py:712) <- Conv3d.forward
                                    (torch/nn/modules/conv.py:717) (estimated from samples)

BIG ALLOCATIONS
  threshold       16.0 MiB          106 native processes reported
  pid 79494       peak 0 MiB        nvidia-smi; nothing surviving at exit; 0 finished
  [...]
                  90 more           native processes with smaller peaks
  no report       0 processes       killed, ended by _exit(), statically linked, or started without the preload; 8
                                    observed processes not checked

PROCESSES
  root            pid 79347         killed by signal 9
  joined          7 processes       7 lost
  forks           at least 72 not captured
                                    forked children of joined processes, which are not observed
  unconnected     72 processes      descendants that never joined (forked children, non-Python processes), sampled from
                                    /proc; peak RSS together 30,692.0 MiB

PROCESS  python (pid 79632)
PERSISTENT GROWTH  outside-allocator memory not judged (too few points)
CUDA allocation floor growth opened over windows 4-12; latest recorded rate 35.8 MiB/s

IMPACT
  CUDA OOM        1                 observed 1 times; last recorded: request 36.0 MiB, free 32.5 MiB, device 0, after
                                    step 0; the target's exit status is not recorded
  growth          35.8 MiB/s        CUDA allocation floor, 10 s windows 4-12, R² 0.81; latest recorded rate
  not freed       3,621.9 MiB       allocated in the last 80 s, not freed for 5 s or more (estimated from samples)
  collections     15                covered collections observed while it grew (full collections, automatic and
                                    explicit)

GPU MEMORY
  allocator peak  29,310.2 MiB      the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   29,834.0 MiB      allocator-reserved bytes, whole run; not added to allocated
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  24,254.0 MiB      tracked requested bytes, not in the step peaks; load 24,254.0 MiB at step 1, 256
                                    times; 1,189 records lost (the native buffer was full): counts and largest peaks may
                                    be low
  cuda:0 OOM request
                  34.9 MiB          step unknown (no committed step source), before the first backward, in setup, stream
                                    3; segment request 36.0 MiB
  live at the OOM 29,216.7 MiB      tracked requested bytes, a lower bound; device free 32.5 MiB; pending free 0 MiB
                                    (observed since attach)
  OOM causes      incomplete        over the limit not established (29,251.6 MiB vs limit 32,126.9 MiB); larger than
                                    steady unavailable (no baseline); retained growth unavailable (no baseline); fitting
                                    freed block not reused not supported (no fitting block freed since the last
                                    allocation)
  allocator after the OOM
                  29,806.0 MiB      reserved, read when the OOM was drained (context only: unwinding may already have
                                    freed memory); active 28,936.5 MiB, cached free 869.5 MiB (split 447.5 MiB)
  events before the OOM
                  4,096             the device's last allocator events; largest allocation 52.3 MiB before the first
                                    backward

EVIDENCE  observed
  allocation site sglang/srt/managers/schedule_batch.py:1413 ScheduleBatch.prepare_for_extend
                  3,587.6 MiB       117 blocks
  2 more recorded entries with --verbose; only the top recorded sites are kept

PROCESS  python (pid 79347)
UNAVAILABLE  evidence missing; evidence covers an observed prefix through step unavailable
No CUDA growth record in this artifact

GPU MEMORY
  allocator peak  332.9 MiB         the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   946.0 MiB         allocator-reserved bytes, whole run; not added to allocated

NEXT
  → inspect the host and process detail
    memsage report --verbose qwen
    machine-readable: memsage report --json qwen
```

Key lines:

- `PROCESS  python (pid 79632)` / `PERSISTENT GROWTH`: the scheduler's CUDA allocation floor grows 35.8 MiB/s over windows 4-12.
- `CUDA OOM        1 ... request 36.0 MiB, free 32.5 MiB` and `live at the OOM 29,216.7 MiB`: the growth ends in the OOM the user sees.
- `allocation site sglang/srt/managers/schedule_batch.py:1413 ScheduleBatch.prepare_for_extend`, 3,587.6 MiB in 117 blocks: the line that copies `pixel_values` to the GPU.
- `1,189 records lost (the native buffer was full)`: some counts may be low.

### memsage preflight report

`memsage preflight --torch --seconds 420`, 2026-11-29:
the scheduler's section and the verdict lines, from the launch's output. Cut:
the sections of the seven other processes, each `UNAVAILABLE  capture
unavailable` (`capture_not_finalized`).

```text
memsage · torch preflight · snapshot · process-508294-01ca1303e92c · overhead not measured
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH
CUDA allocation floor growth opened over windows 21-29; latest recorded rate 34.3 MiB/s

IMPACT
  growth          34.3 MiB/s        CUDA allocation floor, 20 s windows 21-29, R² 1.00; latest recorded rate
  not freed       5,862.2 MiB       allocated in the last 180 s, not freed for 5 s or more (estimated from samples)
  released by gc  232.2 MiB         of 232.2 MiB of old memory freed at sglang/srt/managers/schedule_batch.py:1413
                                    ScheduleBatch.prepare_for_extend: usually held by reference cycles
  freed by a gc   1,596.0 MiB       GPU memory one garbage collection freed, 232.2 MiB of it allocated at
                                    sglang/srt/managers/schedule_batch.py:1413 ScheduleBatch.prepare_for_extend;
                                    allocated memory 24,896.8 MiB -> 23,300.8 MiB, at <frozen os>:808 getenv

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  reserved, unused
                  33.9 MiB/s        unused GPU memory the allocator keeps reserved on cuda:0 grew 2,698.0 MiB in 5 rises
                                    over 76 s, stopped; 1,318.0 MiB unused of 26,366.0 MiB reserved in the last window
                                    it reported, partly used segments not counted; too few attempts to release memory
                                    were seen between the rises: a cache that warms up is not ruled out
                                    (torch.cuda.empty_cache() would tell)

EVIDENCE  observed
  allocation site sglang/srt/managers/schedule_batch.py:1413 ScheduleBatch.prepare_for_extend
                  5,621.3 MiB       192 blocks
  2 more recorded entries with --verbose; only the top recorded sites are kept

COVERAGE
  No GPU training capture (capture_not_finalized)
  live storage cut unavailable: live_storage_missing
  step changes unavailable (unavailable: capture_not_finalized)

NEXT
  → inspect the capture's detail
    memsage report <output> --verbose
    machine-readable: memsage report <output> --json
    check whether growth continues in a long run (command template): memsage run --torch -m sglang.launch_server <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
[...]
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <output>/training
preflight: POTENTIAL LEAK
  Potential leak at cpp/support/dynamic_bitset.h:58 (xgrammar::DynamicBitset::DynamicBitset(int, unsigned int*)): grew 3.9 MiB over 265.95 s (pid 508294)
  Potential leak at cpp/support/compact_2d_array.h:218 (xgrammar::Compact2DArray<xgrammar::ParserState>::PushBack(std::vector<xgrammar::ParserState, std::allocator<xgrammar::ParserState> > const&)): grew 3.9 MiB over 265.95 s (pid 508294)
  Potential leak at cpp/support/compact_2d_array.h:136 (xgrammar::Compact2DArray<std::pair<int, xgrammar::ParserState> >::PushBackInLatestRow(std::pair<int, xgrammar::ParserState> const&)): grew 3.6 MiB over 265.95 s (pid 508294)
  Potential leak at cudnn/lib/libcudnn_graph.so.9 (cudnn::backend::Engine::finalize_internalv): grew 2.1 MiB over 265.95 s (pid 508294)
  Potential leak at cudnn/lib/libcudnn_graph.so.9 (cudnnBackendCreateDescriptor): grew 1004.5 KiB over 260.501 s (pid 508294)
  (14 more growing location(s) not shown (pid 508294))
  Potential leak of GPU memory at sglang/srt/managers/schedule_batch.py:1413 ScheduleBatch.prepare_for_extend: CUDA allocation floor growth opened over windows 21-29; latest recorded rate 34.3 MiB/s (pid 508294)
preflight advisory reports: <output>
capture: 1 + 78 processes, 1408.5 MiB peak (root), incomplete
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `Potential leak of GPU memory at sglang/srt/managers/schedule_batch.py:1413 ScheduleBatch.prepare_for_extend ... 34.3 MiB/s (pid 508294)`: pid 508294 is the scheduler.
- `not freed       5,862.2 MiB` and `allocation site ... schedule_batch.py:1413 ...  5,621.3 MiB  192 blocks`, far ahead of the next site (131.4 MiB).
- `released by gc  232.2 MiB ... usually held by reference cycles`: a collection freed old memory from that line, a hint that a cycle keeps it.
- `No GPU training capture (capture_not_finalized)`: the capture ended with the OOM and the limit, so no holder pass ran.
- The xgrammar and cuDNN host lines (a few MiB each) are not this bug.

### memsage preflight report: rerun on main, 2026-12-06

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-06. **This run did not report the bug.** The CUDA OOM came at wave 10, while the scheduler's GPU growth (45.1 MiB/s) was still an unconfirmed candidate, so no finding was made. The run above confirmed it before its OOM; the next rerun (below) reports it again, as unconfirmed growth. The headline lists native growth in xgrammar, likely the grammar matchers of the requests the bug keeps alive (not confirmed). The scheduler's summary:

```text
POTENTIAL LEAK
  Potential leak at cpp/support/compact_2d_array.h:218
  (xgrammar::Compact2DArray<xgrammar::ParserState>::PushBack(std::vector<xgrammar::ParserState,
  std::allocator<xgrammar::ParserState> > const&)): grew 4.0 MiB over 214.37 s (pid 1423063)
  [...]
UNAVAILABLE  capture unavailable
No GPU training capture (training_capture_manifest_missing)

IMPACT
  freed by a gc   1,574.9 MiB       GPU memory one garbage collection freed; allocated memory 24,831.2 MiB -> 23,256.3
                                    MiB, at compiler.py:81 get_arg_specialization
  GPU growth      not judged        21 time windows watched (840 s) (candidate unconfirmed)
```

### memsage preflight report: rerun on main after memsage-core #1305, 2026-12-07

`memsage preflight --torch --seconds 420` on the bug, one run, with MemSage built from memsage-core `main` at `5ea40a81d` and run on 2026-12-07; Python 3.12, PyTorch 2.8.0+cu128, NVIDIA RTX PRO 4500 Blackwell, driver 595.112.07. No control was run. memsage-core #1305 changed `preflight` so that GPU growth cut short by a CUDA OOM, before a second window could confirm it, is reported as unconfirmed growth; in the same situation the `549bcb17a` run above made no finding and printed "candidate unconfirmed". In this run the CUDA OOM came at wave 9, and the scheduler's growth is reported, not confirmed, at the leaking line. The scheduler's summary:

```text
PERSISTENT GROWTH  not confirmed: the process hit CUDA OOM first
CUDA allocation floor grew 41.2 MiB/s over windows 19-23, until a CUDA OOM 121 s after it began; a second window never
confirmed it

IMPACT
  growth          41.2 MiB/s        CUDA allocation floor, 10 s windows 19-23, R² 0.99; rate of one window, not
                                    confirmed, until a CUDA OOM 121 s after it began
  not freed       4,292.6 MiB       allocated in the last 105 s, not freed for 5 s or more (estimated from samples)
  freed by a gc   1,562.6 MiB       GPU memory one garbage collection freed; allocated memory 24,485.1 MiB -> 22,922.5
                                    MiB, at jit.py:609 run

POTENTIAL LEAK
  Potential leak of GPU memory at sglang/srt/managers/schedule_batch.py:1413 ScheduleBatch.prepare_for_extend: CUDA
  allocation floor grew 41.2 MiB/s over windows 19-23, until a CUDA OOM 121 s after it began; a second window never
  confirmed it (pid 2340759)

EVIDENCE  observed
  allocation site sglang/srt/managers/schedule_batch.py:1413 ScheduleBatch.prepare_for_extend
                  4,155.8 MiB       144 blocks
```

The headline's other `POTENTIAL LEAK` lines are small native host growths in the scheduler (xgrammar, cuDNN; 3.5 MiB at most), like those in the runs above, and not this bug.

### How MemSage points to the problem

A user sees a `POTENTIAL LEAK` with `PERSISTENT GROWTH` of the scheduler's CUDA memory and one dominant site, `schedule_batch.py:1413 ScheduleBatch.prepare_for_extend`, with several GiB not freed and far ahead of any other site. That line is `mm_item.feature = pixel_values.to(self.device, non_blocking=True)`, so the report says directly that per-request image tensors copied to the GPU are never released; preflight adds that a garbage collection released some of them, which points at a reference cycle. From there the fix is to drop `mm_item.feature` when the request finishes, which is what PR #17324 does. `run` adds that the run ended in a CUDA OOM, linking the growth to the crash the user saw.

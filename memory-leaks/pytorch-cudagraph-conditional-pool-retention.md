# PyTorch: CUDA graph conditional nodes keep their private memory pool after `reset()`

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | PyTorch 2.14.1+cu130 (official wheel), CUDA graphs with `while_loop` / `cond` conditional nodes |
| Upstream report | [pytorch/pytorch#201567](https://github.com/pytorch/pytorch/issues/201567), open; reported on 2.14.0+cu130 and nightly 2.16.0.dev20261019 |
| Fix / control | Fix [PR #201639](https://github.com/pytorch/pytorch/pull/201639), open and unmerged; no fixed build exists. Controls: B, the same computation without a conditional node (negative), and C, the bug plus exactly the two surplus pool references released (causal) |
| MemSage status | Reported |

### Summary

Each conditional node captured into a CUDA graph takes two extra references on the graph's private
memory pool, and `CUDAGraph.reset()` releases only one. The pool's use count never returns to zero,
so `torch.cuda.empty_cache()` can never return its segments. In the reproduction, every
capture/reset cycle leaves the whole pool reserved but unused: +580 MiB reserved per cycle
(548 MiB when cuBLAS reuses a cached workspace), of which 548 MiB is reserved, inactive memory. The
causal control, with the two surplus references released, returns the pool.

### Root cause

In `aten/src/ATen/cuda/CUDAGraph.cpp` at v2.14.1:

- `capture_begin` takes one reference on the capture pool.
- `begin_capture_to_conditional_node` and `end_capture_to_conditional_node` each call
  `beginAllocateToPool` again to route allocations into the same pool: +2 references per
  conditional node.
- `reset()` releases one. A pool whose use count is still above zero is never moved to the freeable
  pools, so `empty_cache()` keeps all of its segments.

With one `while_loop` node the use count is 4 at capture and 3 after `reset()`. PR #201639 makes each
conditional-node function release the reference it took.

### Reproduction

- Workload: the issue's `while_loop` reproducer with n = 2048 (`w = randn(n, n) * 0.01`, a body of
  8 x `relu(acc @ w) + acc`, 3 iterations), captured under `torch.cuda.graph(graph, pool=MemPool())`,
  replayed and checked against eager. One cycle: capture, replay, `reset()`, delete the graph,
  `empty_cache()`, drop the pool, `empty_cache()`. 6 cycles per process.
- Arms: A1 (bug, explicit `MemPool`), A2 (bug, the graph's own pool), B (no conditional node),
  C (A1 plus two `torch._C._cuda_releasePool` calls after `reset()`).
- Deviations from the issue: n = 2048 instead of 4096; 6 cycles per process instead of one capture;
  x86_64 RTX PRO 4500 Blackwell instead of the reporter's aarch64 GB300. For the MemSage runs the
  workload was paced (a 6 s sleep per cycle, 20 cycles, about 125 s per run).
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, CPython 3.12.15
  (reproduction) and 3.12.8 (MemSage runs).

### Measured impact

Registered 13-run matrix without MemSage (2026-10-28), 13/13 valid, verdict BUG_REPRODUCED. MiB per
cycle after the pool is dropped and `empty_cache()` runs:

| Arm | Pool at capture | Reserved change | Allocated change | Use counts (capture, reset, releases) | Left after the drop |
|---|---|---|---|---|---|
| A1 (bug) x3 | 580 | +580 (548 in a workspace-reuse cycle) | +32 (0) | 4, 3 | the whole pool |
| A2 (bug) x3 | 580 | +580 (548) | +32 (0) | not observable | the whole pool |
| B (negative) x3 | 448 | 0 | 0 | 2, 1 | nothing |
| C (causal) x3 | 580 | +32 (0) | +32 (0) | 4, 3, 1 | one live 32 MiB segment |

Reserved minus allocated growth is 548 MiB in every A1 cycle and 0 in every C cycle. The 32 MiB of
allocated growth, present in A1, A2 and C alike, is a live cuBLAS workspace inside the pool, a
separate 2.14.x behaviour.

### Limitations

- No upstream fix is merged, so the fix itself is not verified; the conclusion rests on the
  negative control B and the causal control C.
- One host, one GPU, one torch version. The MemSage runs used a paced copy of the workload, one run
  per arm.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` reported a `POTENTIAL LEAK` of unused reserved GPU memory,
9,316.0 MiB, and pointed to a private pool that is still held (a CUDA graph's or a `MemPool`) as the
usual cause. `memsage run --torch` reported the same growth as `PERSISTENT GROWTH` of unused reserved
memory, with the same pool explanation. Neither names the particular pool or what holds it. Both also
report allocation growth at `torch/_ops.py:916`, the cuBLAS workspace kept in the pool, which is not
the pool retention.

A later `preflight --torch` rerun of the bug (2026-12-05) also warned that a 128.0 MiB storage stayed
allocated across the run's peak after its last use. That is not this bug: it is the loop's carried
input, which PyTorch's `while_loop_node` clones at capture and keeps until the call returns. It was a
new bug, reported as [pytorch/pytorch#208324](https://github.com/pytorch/pytorch/issues/208324); see
[pytorch-cudagraph-while-loop-carried-input-kept](../new-bugs/pytorch-cudagraph-while-loop-carried-input-kept.md).

### How it was run

Both modes on the paced bug workload (arm A1, 20 cycles), one run per mode.

| | `run --torch --no-live` | `preflight --torch` |
|---|---|---|
| MemSage build | captured 2026-11-26; the report was rendered on 2026-12-04 with a development build of that day | captured 2026-11-27; the report was rendered with a development build of the same day that words the reserved-pool finding |
| Python | CPython 3.12.8 | CPython 3.12.8 |
| PyTorch | 2.14.1+cu130 | 2.14.1+cu130 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

### memsage run report

`memsage run --torch --no-live`, 2026-11-26, rendered again on 2026-12-04 with `memsage report`.

```text
memsage · torch · overhead not measured   collector 21.1 ms CPU/s, peak RSS 83.4 MiB
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH  outside-allocator memory not judged (too few points)
Unused GPU memory the allocator keeps reserved on cuda:0 grew 9,316.0 MiB in 17 rises over 102 s. Separately, CUDA
memory after each garbage collection grew; latest recorded rate 4.4 MiB/s

IMPACT
  growth          4.4 MiB/s         CUDA memory after each garbage collection, 10 s windows 12-12, R² 1.00; latest
                                    recorded rate
  not freed       64.0 MiB          allocated in the last 20 s, not freed for 5 s or more
  collections     41                covered collections observed while it grew (full collections, automatic and
                                    explicit)

CPU MEMORY
  host peak       1,157.6 MiB       highest resident memory of the training process

GPU MEMORY
  reserved, unused
                  89.1 MiB/s        unused GPU memory the allocator keeps reserved on cuda:0 grew 9,316.0 MiB in 17
                                    rises over 102 s; 9,864.0 MiB unused of 10,568.0 MiB reserved in the last window it
                                    reported, partly used segments not counted; a release was attempted between 16 of
                                    the rises, so a private pool that is still held (a CUDA graph's, a MemPool) is the
                                    usual cause
  allocator peak  1,296.0 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   11,986.0 MiB      allocator-reserved bytes, whole run; not added to allocated
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  1,296.0 MiB       tracked requested bytes, not in the step peaks; setup 1,296.0 MiB

EVIDENCE  observed
  allocation site torch/_ops.py:916 OpOverload.__call__
                  64.0 MiB          2 blocks

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `Unused GPU memory the allocator keeps reserved on cuda:0 grew 9,316.0 MiB in 17 rises over 102 s`:
  the retained pool memory, about 548 MiB per cycle.
- `a release was attempted between 16 of the rises, so a private pool that is still held (a CUDA
  graph's, a MemPool) is the usual cause`: the pool is not returned although the program releases it.
- `reserved peak 11,986.0 MiB` against `allocator peak 1,296.0 MiB`: almost all reserved memory is
  unused.
- `allocation site torch/_ops.py:916 OpOverload.__call__`, 64.0 MiB: the cuBLAS workspace, a separate,
  smaller finding.

### memsage preflight report

`memsage preflight --torch` captured, 2026-11-27; the text below was rendered from
that capture with `memsage report` on a development build of the same day.

```text
preflight: POTENTIAL LEAK
  Potential leak of GPU memory: Unused GPU memory the allocator keeps reserved on cuda:0 grew 9,316.0 MiB in 17 rises over 107 s; a release was attempted between 16 of the rises, so a private pool that is still held (a CUDA graph's, a MemPool) is the usual cause (pid 69522)
  Potential leak of GPU memory at torch/_ops.py:916 OpOverload.__call__: CUDA allocation floor growth opened over windows 3-11; latest recorded rate 5.0 MiB/s (pid 69522)

memsage · torch preflight · snapshot · process-69522-3871045ab504 · overhead not measured
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH
Unused GPU memory the allocator keeps reserved on cuda:0 grew 9,316.0 MiB in 17 rises over 107 s. Separately, CUDA
allocation floor growth opened over windows 3-11; latest recorded rate 5.0 MiB/s

IMPACT
  growth          5.0 MiB/s         CUDA allocation floor, 10 s windows 3-11, R² 0.98; latest recorded rate
  not freed       384.0 MiB         allocated in the last 80 s, not freed for 5 s or more
  collections     41                covered collections observed while it grew (full collections, automatic and
                                    explicit)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  reserved, unused
                  86.5 MiB/s        unused GPU memory the allocator keeps reserved on cuda:0 grew 9,316.0 MiB in 17
                                    rises over 107 s; 9,864.0 MiB unused of 10,632.0 MiB reserved in the last window it
                                    reported, partly used segments not counted; a release was attempted between 16 of
                                    the rises, so a private pool that is still held (a CUDA graph's, a MemPool) is the
                                    usual cause
  cuda:0 outside the step
                  1,360.0 MiB       tracked requested bytes, not in the step peaks; setup 1,360.0 MiB

EVIDENCE  observed
  allocation site torch/_ops.py:916 OpOverload.__call__
                  384.0 MiB         12 blocks

COVERAGE
  No GPU training capture (segmented_spool_uncertified); no training step was seen, so no step changes or allocation
  sites

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
     69522    69517 root    387.0 MiB  386.0 MiB  complete  <case>/pytorch-cudagr...
c10 CPU and pinned allocations are also present in the host stream

analyses of pid 69522 (root):
=== MemSage holders ===
Coverage: complete
dict  (16 of 16 proven, allocated at paced.py:45 in pool_segs)
  Holder        : list[*] -> dict.segments
dict  (16 of 16 proven, allocated at paced.py:45 in pool_segs)
  Holder        : list[*] -> dict.segments
dict  (16 of 16 proven, allocated at paced.py:45 in pool_segs)
  Holder        : list[*] -> dict.segments
list  (16 of 16 proven, allocated at paced.py:46 in pool_segs)
  Holder        : dict.blocks -> list[*]
list  (16 of 16 proven, allocated at paced.py:46 in pool_segs)
  Holder        : list[*] -> dict.blocks
list  (16 of 16 proven, allocated at paced.py:46 in pool_segs)
  Holder        : list[*] -> dict.blocks
list  (16 of 16 proven, allocated at paced.py:46 in pool_segs)
  Holder        : dict.blocks -> list[*]
list  (16 of 16 proven, allocated at paced.py:46 in pool_segs)
  Holder        : list[*] -> dict.blocks
list  (16 of 16 proven, allocated at paced.py:46 in pool_segs)
  Holder        : dict.blocks -> list[*]
host-memory analyses of pid 69522 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention; memsage report --verbose

=== MemSage native memory growth (pid 69522) ===
2.1 MiB grew in stacks with no code to charge (only the C and C++
 runtimes, Python, PyTorch, the CUDA driver or unreadable frames): not judged
```

Key lines:

- `preflight: POTENTIAL LEAK` and `Potential leak of GPU memory: Unused GPU memory the allocator keeps
  reserved on cuda:0 grew 9,316.0 MiB in 17 rises over 107 s; a release was attempted between 16 of
  the rises, so a private pool that is still held (a CUDA graph's, a MemPool) is the usual cause`.
- `9,864.0 MiB unused of 10,632.0 MiB reserved in the last window it reported`.
- `Potential leak of GPU memory at torch/_ops.py:916 OpOverload.__call__`: the cuBLAS workspace
  (about 30 MiB per cycle), not the pool retention.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.12.8, PyTorch 2.14.1+cu130, NVIDIA RTX PRO 4500 Blackwell. The capture rendered afterwards with `memsage report`. The paced workload as above (arm A1, 20 cycles). New since the run above: a 128.0 MiB "held across a peak after its last use" warning, which is not part of the case's bug and is being checked.

```text
preflight: WARN
  [warn] GPU memory held across a peak after its last use
      128.0 MiB of GPU memory stayed allocated across the peak of the run (1,360.0 MiB) after its last observed use:
  128.0 MiB, last used by aten::clone in the run; its release was requested in the run; holder unknown; allocated by aten::zeros
      Checked over 0 steps, to process exit.
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier.

────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH
Unused GPU memory the allocator keeps reserved on cuda:0 grew 9,316.0 MiB in 17 rises over 107 s. Separately, CUDA
allocation floor growth opened over windows 3-11; latest recorded rate 4.9 MiB/s

IMPACT
  growth          4.9 MiB/s         CUDA allocation floor, 10 s windows 3-11, R² 0.99; latest recorded rate
  not freed       384.0 MiB         allocated in the last 80 s, not freed for 5 s or more
  collections     43                covered collections observed while it grew (full collections, automatic and
                                    explicit)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  reserved, unused
                  86.8 MiB/s        unused GPU memory the allocator keeps reserved on cuda:0 grew 9,316.0 MiB in 17
                                    rises over 107 s; 10,412.0 MiB unused of 11,212.0 MiB reserved in the last window it
                                    reported, partly used segments not counted; a release was attempted between 16 of
                                    the rises, so a private pool that is still held (a CUDA graph's, a MemPool) is the
                                    usual cause
  cuda:0 outside the step
                  1,360.0 MiB       tracked requested bytes, not in the step peaks; setup 1,360.0 MiB

POTENTIAL LEAK
  Potential leak of GPU memory: Unused GPU memory the allocator keeps reserved on cuda:0 grew 9,316.0 MiB in 17 rises
  over 107 s; a release was attempted between 16 of the rises, so a private pool that is still held (a CUDA graph's, a
  MemPool) is the usual cause (pid 966136)
  Potential leak of GPU memory at torch/_ops.py:916 OpOverload.__call__: CUDA allocation floor growth opened over
  windows 3-11; latest recorded rate 4.9 MiB/s (pid 966136)

EVIDENCE  observed
  allocation site torch/_ops.py:916 OpOverload.__call__
                  384.0 MiB         12 blocks

NEXT
  → HTML report
    memsage report <capture> --html report.html
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
    966136   966124 root    387.0 MiB  386.0 MiB  complete  .../workload.py
c10 CPU and pinned allocations are also present in the host stream

analyses of pid 966136 (root):
=== MemSage holders ===
Coverage: complete
list  (96 of 96 proven, allocated at leak/pytorch-cudagraph-conditional-pool-retention/workloads/workload.py:45 in pool_segs)
  Root          : __main__.c
                : via dict.c -> dict.orphan -> dict.segments -> list[*] ->
                  dict.blocks -> list
                : 4 of 24 climbed
  Root          : __main__.c
                : via dict.c -> dict.pool_after_reset -> dict.segments ->
                  list[*] -> dict.blocks -> list[*] -> list
                : 4 of 24 climbed
  Root          : __main__.c
                : via dict.c -> dict.pool_after_reset -> dict.segments ->
                  list[*] -> dict.blocks -> list
                : 4 of 24 climbed
  Holder        : dict.blocks -> list[*]
                : list[*] -> dict.blocks
dict  (48 of 48 proven, allocated at leak/pytorch-cudagraph-conditional-pool-retention/workloads/workload.py:44 in pool_segs)
  Root          : __main__.c
                : via dict.c -> dict.pool_after_reset -> dict.segments ->
                  list[*] -> dict
                : 4 of 12 climbed
  Root          : __main__.c
                : via dict.c -> dict.pool_at_capture -> dict.segments -> list[*]
                  -> dict
                : 4 of 12 climbed
  Root          : __main__.c
                : via dict.c -> dict.orphan -> dict.segments -> list[*] -> dict
                : 4 of 12 climbed
  Holder        : list[*] -> dict.segments

=== MemSage holders ===
Coverage: complete
When: mid-run, at 10.1 s, over the completed growth window's survivors
str  (1899 of 1899 proven, allocated at lib/python3.12/linecache.py:139 in updatecache)
  Root          : linecache.cache
                : via dict.cache -> dict.<path> -> tuple[*] -> list[*] -> str
                : 8 of 8 climbed
  Holder        : list[*] -> tuple[*]
host-memory analyses of pid 966136 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention; memsage report --verbose

=== MemSage native memory growth (pid 966136) ===
1.8 MiB grew in stacks with no code to charge (only the C and C++
 runtimes, Python, PyTorch, the CUDA driver or unreadable frames): not judged
```

### How MemSage points to the problem

The reports say that GPU memory the allocator keeps reserved but no tensor uses grows by the same
amount every cycle, although a release is attempted between the rises, and that a private pool that
is still held, a CUDA graph's or a `MemPool`, is the usual cause. That turns "reserved memory keeps
rising" into a question a user can check directly: which graph pool is still referenced after
`reset()`. Inspecting the pool's use count after `reset()` (3 here, against 1 without a conditional
node) leads to the extra references taken by conditional nodes, which is what PR #201639 releases.

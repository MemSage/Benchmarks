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
usual cause. Its causal control, whose pool is returned, has no such line. `memsage run --torch`
reported the same growth as `PERSISTENT GROWTH` of unused reserved memory. Neither names the
particular pool or what holds it.

### How it was run

Both modes on the paced bug workload (arm A1, 20 cycles), one run per arm, 2026-11-26 and 2026-11-27.

| | `run --torch` | `preflight --torch` |
|---|---|---|
| MemSage build (bug) | `743b5167` (2026-11-26) | `b90b17cc` (2026-11-27) |
| MemSage build (causal control C) | a development build of 2026-11-25 | `09b2623d` (2026-11-27) |
| Python | CPython 3.12.8 | CPython 3.12.8 |
| PyTorch | 2.14.1+cu130 | 2.14.1+cu130 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

### What MemSage reported on the bug

- `preflight --torch` (`b90b17cc`): `POTENTIAL LEAK`, unused reserved memory grew 9,316.0 MiB in
  17 rises over 107 s, and "a release was attempted between 16 of the rises, so a private pool that
  is still held (a CUDA graph's, a MemPool) is the usual cause". It also reports allocation growth at
  `torch/_ops.py:916`, 5.0 MiB/s.
- `run --torch` (`743b5167`): `PERSISTENT GROWTH`, unused reserved memory grew 9,316.0 MiB in
  17 rises over 102 s.
- An earlier `run --torch` on `30fe9325` (2026-11-25) gave the same verdict: 9,316 MiB in 18 rises
  over 106 s (88.3 MiB/s), a release attempted between 17 of the rises, reserved peak 12,050 MiB
  against an allocator peak of 1,360 MiB.

### How MemSage points to the problem

The report says that GPU memory the allocator keeps reserved but no tensor uses grows by the same
amount every cycle, although a release is attempted between the rises, and that a private pool that
is still held, a CUDA graph's or a `MemPool`, is the usual cause. That turns "reserved memory keeps
rising" into a question a user can check directly: which graph pool is still referenced after
`reset()`. Inspecting the pool's use count after `reset()` (3 here, against 1 without a conditional node) leads to the extra
references taken by conditional nodes, which is what PR #201639 releases.

### Control

- `preflight --torch`, causal control C (`09b2623d`): no line about unused reserved memory. It does
  report allocation growth at `torch/_ops.py:916`, 4.4 MiB/s, the cuBLAS workspace, as in the bug.
- `run --torch`, on a development build of 2026-11-25 (not the build of the bug run): C had no
  growth of unused reserved memory but reported `PERSISTENT GROWTH` of allocated memory, 4.3 MiB/s,
  the 32 MiB cuBLAS workspace. The negative control B was `NO SUSTAINED GROWTH`.
- The controls were not rerun on `743b5167`.

### What the report does and does not say

- The unused-reserved verdict is what separates the bug from the causal control, and the preflight
  wording names a held private pool as the usual cause.
- It does not name this pool, the conditional node, or the surplus references.
- The allocation growth at `torch/_ops.py:916`, reported for the bug and the control, is the live
  cuBLAS workspace, not the pool retention.
- A run of the unpaced workload (4-7 s) is too short for a verdict: on 2026-11-13 `run --torch` gave
  `LEAK CHECK INCONCLUSIVE`, and `preflight --torch` on `d4180002` was inconclusive because the
  program has no optimizer step.

### Verification record

| Date | Build | Run | Outcome |
|---|---|---|---|
| 2026-10-28 | none | 13-run reproduction matrix | 13/13 valid, BUG_REPRODUCED |
| 2026-11-25 | `30fe9325` | `run --torch`, A1 x1 | `PERSISTENT GROWTH` of unused reserved memory |
| 2026-11-25 | development build | `run --torch`, B x1, C x1 | no unused-reserved growth in either |
| 2026-11-26 | `743b5167` | `run --torch`, A1 x1 | `PERSISTENT GROWTH`, 9,316.0 MiB |
| 2026-11-27 | `b90b17cc` | `preflight --torch`, A1 x1 | `POTENTIAL LEAK`, 9,316.0 MiB, held private pool |
| 2026-11-27 | `09b2623d` | `preflight --torch`, C x1 | no reserved-pool line |

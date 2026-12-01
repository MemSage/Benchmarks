# NVIDIA Warp: graph allocations kept by the user outlive their CUDA graph

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | NVIDIA Warp at `604a8961` (`1.14.0.dev0`, the fix's parent), built from source; released 1.13.0 is also affected |
| Upstream report | [NVIDIA/warp#1429](https://github.com/NVIDIA/warp/issues/1429), closed 2026-05-13; fixed |
| Fix / control | Commit [`277ff6fd`](https://github.com/NVIDIA/warp/commit/277ff6fd1ce087c49eaf9669224909484d6fb6ce), in v1.14.0. The control is the same tree with that commit's change applied, built the same way |
| MemSage status | Reported |

### Summary

An array allocated inside a Warp CUDA graph capture (`wp.clone()`) and kept on a Python object is a
CUDA graph allocation. When the object, its graph and the array go out of scope, the buggy build
leaves graph memory behind every cycle, for the life of the process. In the reproduction the driver's
graph memory in use grows by 32 MiB every cycle (384 MiB after 12 cycles, 4,800 MiB after 150); with
the fix it stays at 32 MiB.

### Root cause

The issue's explanation is that the last launch's allocation is never freed. The fix sets
`graph_destroyed` on every unfreed allocation before freeing it, and no longer erases the entry
first. This case measures the memory, not that mechanism.

### Reproduction

- Each cycle builds a simulation object, captures a graph of 4 substeps, launches it 5 times and drops
  the object, then runs `gc.collect()` and `wp.synchronize()` and reads the driver's graph memory in
  use (`cudaDeviceGetGraphMemAttribute`, `UsedMemCurrent`).
- `clone` mode allocates 1 MiB inside the capture per substep and keeps the last array (the issue's
  `SimClone`); `prealloc` mode allocates once before the capture (the issue's `SimPrealloc`), a second
  control.
- Under MemSage the program also runs one small PyTorch optimizer step per cycle, one cycle per
  second, because MemSage's `--torch` mode judges memory between step boundaries; Warp alone has none.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), CUDA toolkit 12.8, torch 2.9.1+cu128,
  CPython 3.12.8.

### Measured impact

Without MemSage (2026-11-23), 3 launches per row, all identical. Graph memory in use after cycles 1,
2 and 12:

| Mode | Bug | Fixed |
|---|---|---|
| `clone` | 32, 64, 384 MiB (+32 MiB every cycle) | 32, 32, 32 MiB |
| `prealloc` | 0, 0, 0 | 0, 0, 0 |

Over 150 cycles under MemSage the bug reached 4,800 MiB of graph memory and the fix stayed at 32 MiB.

### Limitations

- The 4 MiB of clones per launch cost 32 MiB of graph memory per cycle here; the difference is not
  explained.
- One host, one driver; the PyTorch step is added to the program for MemSage.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` raised a `WARN`: GPU graph memory on cuda:0 grows 32.0 MiB
per step, in the same steps as allocations made during CUDA graph capture and never freed, allocated
in `warp.so` at `wp_alloc_device_async` <- `CudaMempoolAllocator.allocate`, with the advice to free each
array a capture allocates or to allocate it before the capture. `memsage run --torch` reported
`PERSISTENT GROWTH` of GPU memory outside the PyTorch allocator at the leak's rate, without saying
what allocated it.

### How it was run

One run of the bug (`clone` mode) per mode, with one PyTorch step per cycle.

| | `run --torch` | `preflight --torch` |
|---|---|---|
| MemSage build | `743b5167` (2026-11-26) | `fed3500b` (2026-11-27), with a development change to this check |
| Python | CPython 3.12.8 | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 | 2.9.1+cu128 |
| Libraries | Warp at `604a8961`, built from source; CUDA toolkit 12.8 | same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

### What MemSage reported on the bug

- `preflight --torch` (`fed3500b`): `WARN`, GPU graph memory on cuda:0 grows 32.0 MiB/step over
  steps 2-5, in the same steps as allocations made during CUDA graph capture and never freed
  (`warp.so`, allocated at `wp_alloc_device_async` <- `CudaMempoolAllocator.allocate`); the fix it
  gives: free each array a capture allocates, or allocate it before the capture. At `b90b17cc`,
  before that change, `preflight` had no findings.
- `run --torch` (`743b5167`): `PERSISTENT GROWTH` of GPU memory outside the PyTorch allocator, about
  34.1 MiB/s on cuda:0, not attributed.

### How MemSage points to the problem

The preflight warning connects two facts a user would not otherwise link: the driver's CUDA graph
memory grows every step, and in those same steps Warp allocated memory during a graph capture that was
never freed, at a named Warp allocator call. That tells the user the growth comes from arrays created
inside the capture and kept, which is the issue's trigger. Its advice, free those arrays or allocate
them before the capture, is the workaround shown by the issue's `SimPrealloc`, which uses no graph
memory; the upstream fix is Warp v1.14.0.

### Control

Not rerun on the 2026-11-26/27 builds. On 2026-11-23, with an earlier MemSage build (`f6c62773`),
`run --torch` on the fixed build was `NO SUSTAINED GROWTH`, with no growth over 148 s judged, while
the bug was `PERSISTENT GROWTH` at 31.9 MiB/s, "not attributed".

### What the report does and does not say

- `preflight` names Warp, the capture-time allocation and the fix pattern.
- `run` reports the rate but not the owner. Its figure is the process's NVML use less PyTorch's
  reserved bytes, so it includes any other non-PyTorch memory of the process.
- Neither explains why the fixed Warp frees the memory and the bug does not.

### Verification record

| Date | Build | Run | Outcome |
|---|---|---|---|
| 2026-11-23 | none | `clone` and `prealloc`, bug and fixed, 3 launches each | bug +32 MiB/cycle; others flat |
| 2026-11-23 | `f6c62773` | `run --torch`, bug x1, fixed x1, 150 cycles | bug `PERSISTENT GROWTH`, not attributed; fixed `NO SUSTAINED GROWTH` |
| 2026-11-26 | `743b5167` | `run --torch`, bug x1 | `PERSISTENT GROWTH`, about 34.1 MiB/s |
| 2026-11-27 | `b90b17cc` | `preflight --torch`, bug x1 | no findings |
| 2026-11-27 | `fed3500b` | `preflight --torch`, bug x1 | `WARN`, 32.0 MiB/step, capture allocation in `warp.so` |

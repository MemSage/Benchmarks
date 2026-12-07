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

One run of the bug (`clone` mode, 150 cycles, 4 substeps and 5 launches per cycle, paced 1 s) per
mode, with one PyTorch step per cycle (`--torch-steps`).

| | `run --torch --no-live` | `preflight --torch` |
|---|---|---|
| MemSage build | captured 2026-11-30 with a development build of 2026-11-29; the report was rendered on 2026-12-04 with a development build of that day | 2026-11-27 |
| Python | CPython 3.12.8 | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 | 2.9.1+cu128 |
| Libraries | Warp at `604a8961`, built from source; CUDA toolkit 12.8 | same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

### memsage run report

`memsage run --torch --no-live`, 2026-11-30, rendered on 2026-12-04 with `memsage report`.

```text
memsage · torch · overhead not measured   collector 15.7 ms CPU/s, peak RSS 86.3 MiB, attribution windows 141.5 ms
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH  judged from the sampled net NVML residual only
GPU memory outside the PyTorch allocator grows ~31.9 MiB/s on cuda:0 (target-process NVML), ~31.9 MiB/step from step 2,
sampled 19:20:26-19:20:56 UTC; sampled gap growth (net residual), not attributed since arming at step 34: nothing
allocated after arming survived the window

CPU MEMORY
  host peak       1,633.2 MiB       highest resident memory of the training process
  process peak    1,635.6 MiB       pid 121181's own highest resident memory (the kernel's high-water mark, VmHWM); it
                                    ended without its last result (killed, or its connection lost); read from the record
                                    it left; 57.4 MiB in big blocks were live when it stopped
  peak sampled    1,635.6 MiB       highest RSS sampled at an allocation or a big block's free, 0 MiB below the
                                    high-water mark; running then: Path.read_bytes (python3.12/pathlib.py:1020) ← main
                                    (warp-cuda-graph-retained-alloc/workload.py:106) ← …
  big at peak     329.1 MiB         blocks of 16.0 MiB or more live at the sampled peak: 271.7 MiB at Path.read_bytes
                                    (python3.12/pathlib.py:1020) ← main (warp-cuda-graph-retained-alloc/workload.py:106)
                                    ← …; 37.4 MiB at main.<locals>.cycle (warp-cuda-graph-retained-alloc/workload.py:93)
                                    ← …; 20.0 MiB at LiveFacts.attach_cuda (bridge/live_facts.py:2305) ← …
  big allocations 840.8 MiB         8 blocks of 16.0 MiB or more, by Python stack: 543.4 MiB in 2 at Path.read_bytes
                                    (python3.12/pathlib.py:1020) ← main (warp-cuda-graph-retained-alloc/workload.py:106)
                                    ← …; 260.0 MiB in 4 at LiveFacts.attach_cuda (bridge/live_facts.py:2305) ← …; 37.4
                                    MiB in 2 at main.<locals>.cycle (warp-cuda-graph-retained-alloc/workload.py:93) ← …

GPU MEMORY
  GPU peak        17.3 MiB          highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  17.3 MiB          the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   22.0 MiB          allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  17.3 MiB          tracked requested bytes; step 1 in backward; steady 17.3 MiB in backward (steps
                                    2-3), 0 MiB; startup 17.3 MiB in backward; batches during step 1 unknown (no batch
                                    from a DataLoader was seen)
    ACTIVATION    9.1 MiB           53% of the peak
    AUTOGRAD      8.1 MiB           47% of the peak
    call site     9.1 MiB           Linear.forward:134 (torch) <- main.<locals>.cycle:93 <- main:100 <- <module>:114;
                                    ACTIVATION; 53% of the peak; from step 1's startup peak
    call site     8.1 MiB           AddmmBackward0 ← Linear.forward:134 (torch) <- main.<locals>.cycle:93 <- main:100 <-
                                    <module>:11; AUTOGRAD; 47% of the peak
  cuda:0 allocator at peak
                  22.0 MiB          reserved; read at the boundary after step 1; allocated 17.3 MiB, active 17.3 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 4.7 MiB: 4.7 MiB
                                    in split blocks, 0 MiB other; outside the allocator unavailable (no target process
                                    sample)
  cuda:0 outside the allocator
                  31.9 MiB/s        sampled gap growth (net residual), reserved stable at the sample's bracketing
                                    boundaries: grows ~31.9 MiB/s on cuda:0 (target-process NVML), ~31.9 MiB/step from
                                    step 2, sampled 19:20:26-19:20:56 UTC; not attributed since arming at step 34:
                                    nothing allocated after arming survived the window
  cuda:0 outside the step
                  9.1 MiB           tracked requested bytes, not in the step peaks; setup 9.1 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 17.3 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 18 entries in 2 sequences (matched by order); step 1 -> 2 match
                                    confidence 100.0%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `PERSISTENT GROWTH judged from the sampled net NVML residual only` and `GPU memory outside the
  PyTorch allocator grows ~31.9 MiB/s on cuda:0 (target-process NVML), ~31.9 MiB/step from step 2`:
  the leak's rate, about 32 MiB per cycle.
- `not attributed since arming at step 34: nothing allocated after arming survived the window`: the
  report cannot say what allocates it.

### memsage preflight report

`memsage preflight --torch`, 2026-11-27, rendered afterwards with `memsage
report`.

```text
preflight: WARN
  Model bound automatically: Linear and SGD (custom loop).
  [warn] GPU memory outside the PyTorch allocator
      rank 0: GPU graph memory on cuda:0 grows 32.0 MiB/step over steps 2-5, in the same steps as allocations made during CUDA graph capture and never freed (warp.so: 3.0 MiB requested), as of step 5.
        allocated at warp.so+0x977fbd <- warp.so+0x9e046e <- wp_alloc_device_async <- _src/context.py:3458 in CudaMempoolAllocator.allocate (4.0 MiB requested, never freed)
        allocated at warp.so+0x977fbd <- warp.so+0x9e046e <- wp_alloc_device_async (1.0 MiB requested, never freed)
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcublas.so.12 16.3 MiB.
      Where it was allocated:
        libcublas.so.12 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (3.4 s).
      -> Free each array that a CUDA graph capture allocates and the program keeps, once it is no longer needed: it outlives the graph, and destroying the graph does not free it. Or allocate it once, before the capture, and reuse it.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (3.4 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.29 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Requested optimizations that did not run

memsage · torch preflight · snapshot · process-179278-e19f6473f7bc · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

IMPACT
  GPU growth      none seen         10 steps watched

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      17.3 MiB          tracked peak 17.3 MiB at step 1 in optimizer; this run's optimizer: SGD foreach
                                    (inferred); fused=True is an option to compare; by category below, from step 1's
                                    startup peak; the peak is the highest bytes at an analysed point on this device;
                                    devices are never summed
    ACTIVATION    9.1 MiB           53% of the tracked peak
    AUTOGRAD      8.1 MiB           47% of the tracked peak
    call site     9.1 MiB           Linear.forward:134 (torch) <- main.<locals>.cycle:93 <- main:100 <- <module>:114;
                                    ACTIVATION; 53% of the tracked peak; from step 1's startup peak
    call site     8.1 MiB           AddmmBackward0 ← Linear.forward:134 (torch) <- main.<locals>.cycle:93 <- main:100 <-
                                    <module>:11; AUTOGRAD; 47% of the tracked peak
  cuda:0 outside the step
                  9.1 MiB           tracked requested bytes, not in the step peaks; setup 9.1 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 17.3 MiB, is not setup's)
  optimizer       SGD foreach (inferred)
                                    configuration, not what executed

EVIDENCE  observed
  allocation site step 1 · case/warp-cuda-graph-retained-alloc/workload.py:93 in cycle, allocated by aten::addmm
                  9.1 MiB (partial: partial from arming)
                                    2 blocks, most often 8.1 MiB (1 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  3 more recorded entries with --verbose

COVERAGE
  allocation sites measured for 10 steps; of the 10 kept in the record: 9 covered, 1 partial from arming, 0 not covered;
  1 shown, 0 of 16 MiB or more not shown (display limit 3), 9 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.

Configuration bytes, read at close: step limit, after step 5
  trainable parameters, fp32 on cuda:0: 16.2 KiB (2 tensors)
    of which outside the bound optimizers: none
  frozen parameters: none
  gradients on frozen parameters: none
  optimizer state: none
  storage bytes per device, each counted once; read in 0.00 s (sort 0.00 s), 2 items

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
    179278   179274 root    747.8 MiB  747.4 MiB  complete  <case>/warp-cuda-grap...
c10 CPU and pinned allocations are also present in the host stream
host-memory analyses of pid 179278 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention, holders; memsage report --verbose

=== MemSage native memory growth (pid 179278) ===
1.1 MiB grew in stacks with no code to charge (only the C and C++
 runtimes, Python, PyTorch, the CUDA driver or unreadable frames): not judged
```

Key lines:

- `[warn] GPU memory outside the PyTorch allocator` with `GPU graph memory on cuda:0 grows 32.0
  MiB/step over steps 2-5, in the same steps as allocations made during CUDA graph capture and never
  freed`.
- `allocated at warp.so+0x977fbd <- warp.so+0x9e046e <- wp_alloc_device_async <- _src/context.py:3458
  in CudaMempoolAllocator.allocate (4.0 MiB requested, never freed)`: the Warp allocation made during
  capture.
- `-> Free each array that a CUDA graph capture allocates and the program keeps ... Or allocate it
  once, before the capture, and reuse it.`: the workaround.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.12.8, PyTorch 2.9.1+cu128, NVIDIA RTX PRO 4500 Blackwell. The capture rendered afterwards with `memsage report`.

```text
preflight: WARN
  Model bound automatically: Linear and SGD (custom loop).
  [warn] GPU memory outside the PyTorch allocator
      rank 0: GPU graph memory on cuda:0 grows 32.0 MiB/step over steps 2-5, in the same steps as allocations made during CUDA graph capture and never freed (warp.so: 3.0 MiB requested), as of step 5.
        allocated at warp.so+0x977fbd <- warp.so+0x9e046e <- wp_alloc_device_async <- _src/context.py:3458 in CudaMempoolAllocator.allocate (4.0 MiB requested, never freed)
        allocated at warp.so+0x977fbd <- warp.so+0x9e046e <- wp_alloc_device_async (1.0 MiB requested, never freed)
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcublas.so.12 16.3 MiB.
      Where it was allocated:
        libcublas.so.12 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (3.4 s).
      -> Free each array that a CUDA graph capture allocates and the program keeps, once it is no longer needed: it outlives the graph, and destroying the graph does not free it. Or allocate it once, before the capture, and reuse it.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (3.4 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.30 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Requested optimizations that did not run

────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

IMPACT
  GPU growth      none seen         10 steps watched

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      17.3 MiB          tracked peak 17.3 MiB at step 1 in optimizer; this run's optimizer: SGD foreach
                                    (inferred); fused=True is an option to compare; by category below, from step 1's
                                    startup peak; the peak is the highest bytes at an analysed point on this device;
                                    devices are never summed
    ACTIVATION    9.1 MiB           53% of the tracked peak
    AUTOGRAD      8.1 MiB           47% of the tracked peak
    call site     9.1 MiB           Linear.forward:134 (torch) <- main.<locals>.cycle:93 <- main:100 <- <module>:114;
                                    ACTIVATION; 53% of the tracked peak; from step 1's startup peak
    call site     8.1 MiB           AddmmBackward0 ← Linear.forward:134 (torch) <- main.<locals>.cycle:93 <- main:100 <-
                                    <module>:11; AUTOGRAD; 47% of the tracked peak
  cuda:0 outside the step
                  9.1 MiB           tracked requested bytes, not in the step peaks; setup 9.1 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 17.3 MiB, is not setup's)
  optimizer       SGD foreach (inferred)
                                    configuration, not what executed

EVIDENCE  observed
  allocation site step 1 · leak/warp-cuda-graph-retained-alloc/workload.py:93 in cycle, allocated by aten::addmm
                  9.1 MiB (partial: partial from arming)
                                    2 blocks, most often 8.1 MiB (1 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  3 more recorded entries with --verbose

NEXT
  → HTML report
    memsage report <capture> --html report.html
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Configuration bytes, read at close: step limit, after step 5
  trainable parameters, fp32 on cuda:0: 16.2 KiB (2 tensors)
    of which outside the bound optimizers: none
  frozen parameters: none
  gradients on frozen parameters: none
  optimizer state: none
  storage bytes per device, each counted once; read in 0.00 s (sort 0.00 s), 2 items

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
    973647   973639 root    748.1 MiB  747.6 MiB  complete  leak/warp-...
c10 CPU and pinned allocations are also present in the host stream
host-memory analyses of pid 973647 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention, holders, holders; memsage report --verbose

=== MemSage native memory growth (pid 973647) ===
4.2 MiB grew in stacks with no code to charge (only the C and C++
 runtimes, Python, PyTorch, the CUDA driver or unreadable frames): not judged
```

### How MemSage points to the problem

The preflight warning connects two facts a user would not otherwise link: the driver's CUDA graph
memory grows every step, and in those same steps Warp allocated memory during a graph capture that was
never freed, at a named Warp allocator call. That tells the user the growth comes from arrays created
inside the capture and kept, which is the issue's trigger. Its advice, free those arrays or allocate
them before the capture, is the workaround shown by the issue's `SimPrealloc`, which uses no graph
memory; the upstream fix is Warp v1.14.0. The `run` report shows only that GPU memory outside the
PyTorch allocator grows.

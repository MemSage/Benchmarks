# TorchMetrics: `Metric.update` keeps every step's autograd graph alive

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | torchmetrics 0.7.2 (PyPI wheel), with PyTorch 2.9.1 |
| Upstream report | [Lightning-AI/torchmetrics#890](https://github.com/Lightning-AI/torchmetrics/issues/890), "Inefficient memory consumption by MeanMetric"; fixed |
| Fix / control | [PR #902](https://github.com/Lightning-AI/torchmetrics/pull/902) (merge `8c052e76`), released in 0.7.3; the control is the 0.7.3 wheel |
| MemSage status | Reported |

### Summary

torchmetrics 0.7.2 runs `Metric.update` with gradient mode unchanged. When a metric is updated with
predictions that require grad, its accumulator state becomes the head of an autograd graph that grows
every step, and each step's saved tensors stay alive until the metric is reset or the process ends.
In the reproduction (`MeanSquaredError`, batch 4096 x 1024) that is exactly 16 MiB per optimizer step:
allocated CUDA memory rose from 81.27 to 529.27 MiB over 28 steps, while 0.7.3 stayed flat.

### Root cause

`Metric._wrap_update` calls `update` with grad mode unchanged. `MeanSquaredError.update` does
`sum_squared_error += torch.sum(diff * diff)` with `diff = preds - target`. When `preds` requires grad,
the state tensor gets a `grad_fn`, and every later update chains
`AddBackward0 -> SumBackward0 -> MulBackward0 (saves diff) -> SubBackward0 -> AddmmBackward0` onto it.
`loss.backward()` frees only the nodes on the loss path; the metric's branch and its saved `diff`
survive. 0.7.3 wraps the update in `torch.set_grad_enabled(self._enable_grad)`.

0.7.2's `forward()` already updates under `torch.no_grad()`, so only direct `metric.update(...)` calls
are affected.

### Reproduction

- `nn.Linear(1024, 1024)`, AdamW (lr 1e-3), `torch.manual_seed(0)`; per step a fresh
  `randn(4096, 1024)` input and target on `cuda:0`; `torchmetrics.MeanSquaredError()`; 30 optimizer
  steps, CUDA allocated memory read at every step boundary.
- Bug: `metric.update(preds, y)` on 0.7.2. Controls: the same on 0.7.3; `metric(preds, y)` (forward)
  on both versions; and the update under `torch.no_grad()` on 0.7.2.
- Deviations: the issue reports `MeanMetric` and host RAM (16+ GB) with no runnable reproducer; this
  case uses `MeanSquaredError` on a GPU. Both go through the same base-class wrapper that PR #902 fixes.
- Hardware and runtime (reproduction): NVIDIA RTX PRO 4500 Blackwell, CPython 3.12.15,
  torch 2.9.1+cu130. The 2026-11-25 MemSage runs used CPython 3.12.8 and torch 2.9.1+cu128.

### Measured impact

Without MemSage (2026-10-22), 3 runs of each configuration:

| Configuration | Allocated, step 2 to 30 | Per step, steps 3-30 | Metric-state graph at step 30 |
|---|---|---|---|
| 0.7.2 `update` (bug) | 81.27 -> 529.27 MiB | exactly +16.0000 MiB, R² 1.0 | 182 nodes, 480 MiB saved |
| 0.7.3 `update` (fix) | 49.27 -> 49.27 MiB | 0 | none |
| forward, 0.7.2 and 0.7.3 | 65.27 -> 65.27 MiB | 0 | none |
| 0.7.2 `update` under `no_grad` | 49.27 -> 49.27 MiB | 0 | none |

The retained 16 MiB per step is the saved `diff` (4096 x 1024 fp32). Reserved memory grows only in
the bug (206 -> 654 MiB). Losses and the final metric value are identical across versions.

### Limitations

- `MeanMetric` itself, the issue's host-RAM magnitude and a real training job are not reproduced.
- One host, one GPU.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported CUDA allocated bytes growing 16.0 MiB per step over
steps 3-7, all of it allocated at `functional/regression/mse.py:31`, the line that creates the
retained `diff`. `memsage preflight --torch` reported a `POTENTIAL LEAK` of 16.0 MiB per step at the
same site. Neither names the holder, a C++ autograd node.

### How it was run

One run of the bug (configuration `B-upd`, 30 steps, under the case's pacing wrapper) per mode:
`run` on 2026-11-30, `preflight` on 2026-11-25.

| | `run --torch --no-live` | `preflight --torch --steps 10` |
|---|---|---|
| MemSage build | captured with a development build of 2026-11-29; the report was rendered on 2026-12-04 with a development build of that day | a MemSage development build of 2026-11-25 |
| Pacing | 4 s per step | 1 s per step |
| Python | CPython 3.12.8 | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 | 2.9.1+cu128 |
| Libraries | torchmetrics 0.7.2 | same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

### memsage run report

`memsage run --torch --no-live`, 2026-11-30, rendered on 2026-12-04 with `memsage report`.

```text
memsage · torch · overhead not measured   holder pass paused 163 ms, collector 14.0 ms CPU/s, peak RSS 85.9 MiB
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH  outside-allocator memory not judged (reserved changing)
CUDA allocated bytes grew 16.0 MiB per step over steps 3-7

IMPACT
  growth          16.0 MiB/step     rise in allocated bytes per step, at the optimizer post-hook, steps 3-7, R² 1.00
  not freed       16.0 MiB          1 block allocated in step 9, not freed by step 10
  growth share    100%              of the 16.0 MiB growth in step 9 (not freed ÷ growth)

CPU MEMORY
  host peak       1,295.5 MiB       highest resident memory of the training process
  process peak    1,297.2 MiB       pid 107736's own highest resident memory (the kernel's high-water mark, VmHWM); it
                                    ended without its last result (killed, or its connection lost); read from the record
                                    it left; 58.8 MiB in big blocks were live when it stopped
  peak sampled    1,297.2 MiB       highest RSS sampled at an allocation or a big block's free, 0 MiB below the
                                    high-water mark; running then: main
                                    (torchmetrics-autograd-graph-retention/workload.py:82) ← …
  big at peak     90.8 MiB          blocks of 16.0 MiB or more live at the sampled peak: 38.7 MiB at _multi_tensor_adam
                                    (torch/optim/adam.py:777) ← main
                                    (torchmetrics-autograd-graph-retention/workload.py:94) ← …; 20.0 MiB at
                                    LiveFacts.attach_cuda (bridge/live_facts.py:2305) ← …; 16.0 MiB at main
                                    (torchmetrics-autograd-graph-retention/workload.py:78) ← …
  big allocations 1,290.8 MiB       68 blocks of 16.0 MiB or more, by Python stack: 480.0 MiB in 30 at main
                                    (torchmetrics-autograd-graph-retention/workload.py:78) ← …; 480.0 MiB in 30 at main
                                    (torchmetrics-autograd-graph-retention/workload.py:79) ← …; 260.0 MiB in 4 at
                                    LiveFacts.attach_cuda (bridge/live_facts.py:2305) ← …

GPU MEMORY
  GPU peak        625.3 MiB         highest allocated bytes observed during recorded step 30; includes the in-step
                                    maximum
  allocator peak  625.3 MiB         the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   654.0 MiB         allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak     625.3 MiB         cuda:0 (GPU-…) allocated, whole run; reserved 654.0 MiB; lower bound
                                    (reset_race_possible)
  cuda:0 peak by phase
                  625.3 MiB         tracked requested bytes; step 30 in backward; steady 193.3 MiB in backward (steps
                                    2-3), +432.0 MiB; startup 153.3 MiB in backward; 26 later steps 10% above the steady
                                    peak or in another phase; batches during step 30 unknown (no batch from a DataLoader
                                    was seen); usage layer (matched by order): live through step 3 509.3 MiB, held
                                    across steps 68.0 MiB, periodic transient 48.0 MiB; taken at 625.3 MiB, 3.05e-05 MiB
                                    below the tracked peak
    ACTIVATION    521.1 MiB         83% of the peak
    INPUT         32.0 MiB          5% of the peak
    TEMPORARY     32.0 MiB          5% of the peak
    INTERMEDIATE  16.0 MiB          3% of the peak
    AUTOGRAD      8.1 MiB           1% of the peak
    OPTIMIZER_STATE
                  8.0 MiB           1% of the peak
    call site     480.0 MiB         _mean_squared_error_update:31 <- MeanSquaredError.update:82 <-
                                    Metric._wrap_update.<locals>.wrap; ACTIVATION; 77% of the peak; copy at 625.3 MiB,
                                    3.05e-05 MiB below the peak
    call site     44.1 MiB          AddmmBackward0 ← Linear.forward:134 (torch) <- main:84 <- <module>:130 <-
                                    <module>:23; TEMPORARY 32.0 MiB + AUTOGRAD 8.1 MiB; 7% of the peak
    call site     32.0 MiB          main:82 <- <module>:130 <- <module>:23; INPUT; 5% of the peak
    call site     25.1 MiB          Linear.forward:134 (torch) <- main:84 <- <module>:130 <- <module>:23; ACTIVATION; 4%
                                    of the peak
    call site     16.0 MiB          mse_loss:3885 (torch) <- main:85 <- <module>:130 <- <module>:23; ACTIVATION; 3% of
                                    the peak
    call site     16.0 MiB          MseLossBackward0 ← mse_loss:3885 (torch) <- main:85 <- <module>:130 <- <module>:23;
                                    INTERMEDIATE; 3% of the peak
    other sites   12.0 MiB          2% of the peak
  cuda:0 allocator at peak
                  654.0 MiB         reserved; read at the boundary after step 30; allocated 577.3 MiB, active 577.3 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 76.7 MiB: 12.7
                                    MiB in split blocks, 64.0 MiB other; outside the allocator unavailable (no target
                                    process sample)
  cuda:0 outside the allocator
                  unavailable (reserved changing)
                                    outside the allocator: not judged (reserved changing)
  cuda:0 outside the step
                  109.1 MiB         tracked requested bytes, not in the step peaks; setup 109.1 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 153.3 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 40 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 42.9%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

EVIDENCE  observed
  allocation site functional/regression/mse.py:31 _mean_squared_error_update
                  16.0 MiB/step     1 block

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  NO LEAK DETECTED (host memory)                                    ║
║     Evidence: no growing site in 1 growth window                   ║
╚════════════════════════════════════════════════════════════════════╝
Status: NO LEAK DETECTED (host memory)
```

Key lines:

- `CUDA allocated bytes grew 16.0 MiB per step over steps 3-7` (`R² 1.00`), with `growth share 100%`:
  every step keeps all of its growth.
- `allocation site functional/regression/mse.py:31 _mean_squared_error_update`, `16.0 MiB/step`: the
  surviving bytes come from one line inside the metric's update.
- `call site 480.0 MiB _mean_squared_error_update:31 <- MeanSquaredError.update:82`: by step 30 that
  line holds 77% of the peak.
- `NO LEAK DETECTED (host memory)`: the leak is in CUDA memory only.

### memsage preflight report

`memsage preflight --torch --steps 10` on a MemSage development build of 2026-11-25. This is what
`preflight` printed when the program stopped, from the final snapshot on; the workload's own output
and the interim report printed during training are left out.

```text
memsage · torch preflight · snapshot · process-1331381-1cc7d485f45c · overhead not measured
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH
CUDA allocated bytes grew 16.0 MiB per step over steps 3-7

IMPACT
  growth          16.0 MiB/step     rise in allocated bytes per step, at the optimizer post-hook, steps 3-7, R² 1.00
  not freed       16.0 MiB          1 block allocated in step 8, not freed by step 9
  growth share    100%              of the 16.0 MiB growth in step 8 (not freed ÷ growth)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      305.3 MiB         tracked peak 305.3 MiB at step 10 in backward; by category below; the peak is the
                                    highest bytes at an analysed point on this device; devices are never summed
    ACTIVATION    201.1 MiB         66% of the tracked peak
    INPUT         32.0 MiB          10% of the tracked peak
    TEMPORARY     32.0 MiB          10% of the tracked peak
    INTERMEDIATE  16.0 MiB          5% of the tracked peak
    AUTOGRAD      8.1 MiB           3% of the tracked peak
    OPTIMIZER_STATE
                  8.0 MiB           3% of the tracked peak
    GRADIENT      4.0 MiB           1% of the tracked peak
    PARAMETER     4.0 MiB           1% of the tracked peak
    call site     160.0 MiB         _mean_squared_error_update:31 <- MeanSquaredError.update:82 <-
                                    Metric._wrap_update.<locals>.wrap; ACTIVATION; 52% of the tracked peak; copy at
                                    305.3 MiB, 3.05e-05 MiB below the peak
    call site     44.1 MiB          AddmmBackward0 ← Linear.forward:134 (torch) <- main:84 <- <module>:130 <-
                                    <module>:23; TEMPORARY 32.0 MiB + AUTOGRAD 8.1 MiB + GRADIENT 4.0 MiB; 14% of the
                                    tracked peak
    call site     32.0 MiB          main:82 <- <module>:130 <- <module>:23; INPUT; 10% of the tracked peak
    call site     25.1 MiB          Linear.forward:134 (torch) <- main:84 <- <module>:130 <- <module>:23; ACTIVATION; 8%
                                    of the tracked peak
    call site     16.0 MiB          mse_loss:3885 (torch) <- main:85 <- <module>:130 <- <module>:23; ACTIVATION; 5% of
                                    the tracked peak
    other sites   28.1 MiB          9% of the tracked peak
  cuda:0 outside the step
                  109.1 MiB         tracked requested bytes, not in the step peaks; setup 109.1 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 153.3 MiB, is not setup's)
  optimizer       AdamW foreach (inferred)
                                    configuration, not what executed

EVIDENCE  observed
  allocation site step 2 · case/torchmetrics-autograd-graph-retention/workload.py:82 in main, allocated by
                  aten::_to_copy
                  32.0 MiB          2 × 16.0 MiB; allocated since the step-1 post-hook, still live at the step-2
                                    optimizer post-hook, process-wide; covered
  12 more recorded entries with --verbose

COVERAGE
  GPU peak and allocation sites recorded
  allocation sites partial (growth_recording)
  allocation sites measured for 7 steps; of the 7 kept in the record: 6 covered, 1 partial from arming, 0 not covered; 3
  shown, 4 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch paced.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>
preflight: POTENTIAL LEAK
  Potential leak of GPU memory at functional/regression/mse.py:31 _mean_squared_error_update: CUDA allocated bytes grew 16.0 MiB per step over steps 3-7 (pid 1331381)
  Model bound automatically: Linear and AdamW (custom loop).
  [pass] GPU memory outside the PyTorch allocator
      No growth in GPU memory the ledger observed outside the PyTorch allocator (families: context, host, linear; 1 device(s) over 1 rank(s); IPC imports and VMM imports not judged: no such call observed), as of step 10.
      Outside the allocator at step 10, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcublas.so.12 16.3 MiB.
      Where it was allocated:
        libcublas.so.12 16.3 MiB in 6 allocations (no symbols)
      Checked over 10 steps (11.6 s).
      note: IPC imports were not judged: no IPC call was observed in a process with a step window (workers that never bind, such as torch.multiprocessing children, are not observed).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 10 steps (11.6 s).
      note: MemSage ran a garbage collection at every step boundary of the window (10 in all, 0.56 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Requested optimizations that did not run
preflight advisory reports: <capture>
capture: 1 + 0 processes, 548.0 MiB peak (root), complete; stopped at --steps 10
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `preflight: POTENTIAL LEAK` and `Potential leak of GPU memory at functional/regression/mse.py:31
  _mean_squared_error_update: CUDA allocated bytes grew 16.0 MiB per step over steps 3-7`.
- `call site 160.0 MiB _mean_squared_error_update:31 <- MeanSquaredError.update:82 <-
  Metric._wrap_update.<locals>.wrap`: the call path, through torchmetrics' update wrapper.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.12.3, PyTorch 2.9.1+cu130, NVIDIA RTX PRO 4500 Blackwell. MemSage's console output as printed; the workload's own lines are cut (`[...]`).

```text
[...]
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH
CUDA allocated bytes grew 16.0 MiB per step over steps 3-7

IMPACT
  growth          16.0 MiB/step     rise in allocated bytes per step, at the optimizer post-hook, steps 3-7, R² 1.00
  not freed       16.0 MiB          1 block allocated in step 8, not freed by step 9
  growth share    100%              of the 16.0 MiB growth in step 8 (not freed ÷ growth)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      305.3 MiB         tracked peak 305.3 MiB at step 10 in backward; by category below; the peak is the
                                    highest bytes at an analysed point on this device; devices are never summed
    ACTIVATION    201.1 MiB         66% of the tracked peak
    INPUT         32.0 MiB          10% of the tracked peak
    TEMPORARY     32.0 MiB          10% of the tracked peak
    INTERMEDIATE  16.0 MiB          5% of the tracked peak
    AUTOGRAD      8.1 MiB           3% of the tracked peak
    OPTIMIZER_STATE
                  8.0 MiB           3% of the tracked peak
    GRADIENT      4.0 MiB           1% of the tracked peak
    PARAMETER     4.0 MiB           1% of the tracked peak
    call site     160.0 MiB         _mean_squared_error_update:31 <- MeanSquaredError.update:82 <-
                                    Metric._wrap_update.<locals>.wrap; ACTIVATION; 52% of the tracked peak; copy at
                                    305.3 MiB, 3.05e-05 MiB below the peak
    call site     44.1 MiB          AddmmBackward0 ← Linear.forward:134 (torch) <- main:84 <- <module>:130 <-
                                    <module>:23; TEMPORARY 32.0 MiB + AUTOGRAD 8.1 MiB + GRADIENT 4.0 MiB; 14% of the
                                    tracked peak
    call site     32.0 MiB          main:82 <- <module>:130 <- <module>:23; INPUT; 10% of the tracked peak
    call site     25.1 MiB          Linear.forward:134 (torch) <- main:84 <- <module>:130 <- <module>:23; ACTIVATION; 8%
                                    of the tracked peak
    call site     16.0 MiB          mse_loss:3885 (torch) <- main:85 <- <module>:130 <- <module>:23; ACTIVATION; 5% of
                                    the tracked peak
    call site     16.0 MiB          MseLossBackward0 ← mse_loss:3885 (torch) <- main:85 <- <module>:130 <- <module>:23;
                                    INTERMEDIATE; 5% of the tracked peak
    call site     4.0 MiB           Adam._init_group:177 (torch) <- main:94 <- <module>:130 <- <module>:23;
                                    OPTIMIZER_STATE; 1% of the tracked peak
    call site     4.0 MiB           Adam._init_group:181 (torch) <- main:94 <- <module>:130 <- <module>:23;
                                    OPTIMIZER_STATE; 1% of the tracked peak
    call site     4.0 MiB           main:58 <- <module>:130 <- <module>:23; PARAMETER; 1% of the tracked peak
  cuda:0 outside the step
                  109.1 MiB         tracked requested bytes, not in the step peaks; setup 109.1 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 153.3 MiB, is not setup's)
  optimizer       AdamW foreach (inferred)
                                    configuration, not what executed

POTENTIAL LEAK
  Potential leak of GPU memory at functional/regression/mse.py:31 _mean_squared_error_update: CUDA allocated bytes grew
  16.0 MiB per step over steps 3-7 (pid 990728)

EVIDENCE  observed
  allocation site step 2 · leak/torchmetrics-autograd-graph-retention/workload.py:82 in main, allocated by
                  aten::_to_copy
                  32.0 MiB          2 × 16.0 MiB; allocated since the step-1 post-hook, still live at the step-2
                                    optimizer post-hook, process-wide; covered
  12 more recorded entries with --verbose

NEXT
  → HTML report
    memsage report <capture> --html report.html
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch leak/torchmetrics-autograd-graph-retention/paced.py <same arguments>
GPU training evidence and analysis: <capture>/training
```

### How MemSage points to the problem

The reports show a steady 16.0 MiB per step of CUDA memory that survives every step, all of it
allocated at one line inside torchmetrics, `_mean_squared_error_update` (`mse.py:31`), during
`MeanSquaredError.update`. A tensor created inside a metric update that outlives the step is a
tensor saved for backward by an autograd graph the training loop never frees, so the user checks
whether the metric state requires grad (it does, with a growing `grad_fn` chain). The fix is to run
the update without gradients, which is what torchmetrics 0.7.3 does.

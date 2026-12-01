# Lightning: `AsyncCheckpointIO` snapshots checkpoints on the GPU

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch Lightning `62e49e02` (`2.6.0-255-g62e49e021`, `AsyncCheckpointIO`), PyTorch 2.9.1+cu128 |
| Upstream report | [Lightning-AI/pytorch-lightning#21630](https://github.com/Lightning-AI/pytorch-lightning/issues/21630), closed by the fix |
| Fix / control | [PR #22092](https://github.com/Lightning-AI/pytorch-lightning/pull/22092), "Stage AsyncCheckpointIO tensor snapshots on CPU", merged 2026-11-27 as `4882f6bd`; the bug arm is its parent |
| MemSage status | Reported |

### Summary

`AsyncCheckpointIO` writes checkpoints on a background thread and first takes a point-in-time
snapshot of every tensor with `t.detach().clone()`. For CUDA tensors the snapshot is made on the GPU
and stays there until the writer has saved it, so when saves come faster than the writer finishes
them, each pending checkpoint keeps a full GPU copy of the weights and optimizer state. In the
reproduction the peak is 14,354.3 MiB against 2,578.3 MiB with the fix's CPU snapshot (7 saves
queued). The copy itself is needed; its device is wrong.

### Root cause

`_clone_tensor` in `lightning/pytorch/plugins/io/async_plugin.py` is:

```python
t.detach().clone()
```

which copies on the tensor's own device. `save_checkpoint` applies it to the whole checkpoint, then
queues the write on a one-thread `ThreadPoolExecutor`; the queued call holds the copies until it runs.
The fix is `t.detach().to(device="meta" if t.is_meta else "cpu", copy=True)`: pending snapshots live
in host memory. The reporter's 15 GB checkpoint raised allocated GPU memory from 21.54 GB to 37.54 GB
at the clone; with the CPU snapshot it stayed at 21.54 GB.

### Reproduction

- A Lightning `Trainer` on one GPU: two bias-free `Linear(8192, 8192)` fp32 (512 MiB of weights), Adam
  (two 512 MiB states), 8 batches of 64 × 8192, `max_steps=8`, `AsyncCheckpointIO`, a checkpoint every
  step (`save_top_k=-1`). Each checkpoint holds 1.5 GiB of CUDA tensors and takes about a second to
  write, longer than a step, so saves queue.
- Arms: `bug` (`t.detach().clone()`, the parent commit), `fixed` (the fix commit), and an ablation
  `no_copy` (`t.detach()`, no snapshot) to show the copy is needed.
- Deviations: a small synthetic model instead of the reporter's 15 GB checkpoint; the same mechanism
  and direction.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.99.02; torch 2.9.1+cu128,
  CPython 3.12.8. Run 2026-11-28, one launch per arm.

### Measured impact

Measured without MemSage.

| | Bug (`62e49e02`) | Fixed (`4882f6bd`) | `no_copy` (ablation) |
|---|---|---|---|
| Peak allocated | 14,354.3 MiB | 2,578.3 MiB | 2,578.3 MiB |
| Allocated after each save | 3,602.3 → 14,354.3 MiB, +1,536.0 MiB per pending save | 2,066.3 MiB, flat | 2,066.3 MiB, flat |
| Writes queued after a save (max) | 7 | 4 | 7 |
| Checkpoints holding their save's values | 8 of 8 | 8 of 8 | 1 of 8 |
| `Trainer.fit` | 14.9 s | 11.6 s | 16.6 s |

Without a snapshot only the last checkpoint is right, so removing the copy is not a fix.

### Limitations

- One launch per arm, one small model, one host and torch version; no multi-GPU or distributed
  checkpoint backend.
- The growth depends on the writer being slower than a step.

## Part 2: MemSage report

### Verdict

**Reported.** One `memsage preflight --torch --gpu-capture` run of the bug arm, over its default
five-step window, named the snapshot's allocation site and size once per step:
`plugins/io/async_plugin.py:115 in _clone_tensor`, 1,536.0 MiB (6 × 256.0 MiB, one checkpoint's
weights and Adam states), still live at the next step's optimizer post-hook. It reported no peak copy,
which is right here, because the copy is needed. It did not say the copy belongs on the CPU, and it
counts the snapshots as optimizer state and parameters. It runs on a development build.

### How it was run

`memsage preflight --torch --gpu-capture` of the bug arm, once, 2026-11-29 (UTC), with the default
five-step window (the target is stopped at the window's end). Run on a MemSage development build
(`fa631ba8`), before the change it carries merged on 2026-11-29. `memsage run` was not run. The
recorded run is the third launch of the bug arm; the first two gave no GPU analysis (a
temporary-directory path too long for a socket, then a missing MemSage dependency) and are not
results.

| | |
|---|---|
| MemSage build | `fa631ba8` (development build) |
| Python | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 |
| Libraries | PyTorch Lightning `62e49e02` |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

Not run for this case.

### memsage preflight report

`memsage preflight --torch --gpu-capture` on development build `fa631ba8`, launched 2026-11-29 (UTC). The text is the preflight command's own output (paths shortened; lines printed by the workload itself cut as `[...]`). `memsage report --json` on the capture lists no peak-copy group (`"groups": []`).

```text
preflight: recording until the target exits, 5 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
[...]
GPU preflight process-142303-7d323caf8b83: inconclusive autograd_detail_inferred
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3 shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
    note: coverage assumes memsage's allocator-history settings stayed in place between boundaries
    note: another thread allocating during a snapshot can move a block to the next step
    Step 2 (allocated since the step-1 post-hook, still live at the step-2 optimizer post-hook, process-wide; covered): 2,050.0 MiB in 11 blocks
      1,536.0 MiB  6 × 256.0 MiB  plugins/io/async_plugin.py:115 in _clone_tensor
      2.0 MiB  1 × 2.0 MiB  fabric/utilities/apply_func.py:104 in batch_to
      4 B  1 × 4 B  loops/optimization/automatic.py:59 in _clone_loss
      4 B  1 × 4 B  loops/optimization/automatic.py:83 in from_training_step_output
      512.0 MiB  2 blocks allocated without a Python frame or observed operator (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 3 (allocated since the step-2 post-hook, still live at the step-3 optimizer post-hook, process-wide; covered): 2,050.0 MiB in 11 blocks
      1,536.0 MiB  6 × 256.0 MiB  plugins/io/async_plugin.py:115 in _clone_tensor
      2.0 MiB  1 × 2.0 MiB  fabric/utilities/apply_func.py:104 in batch_to
      4 B  1 × 4 B  loops/optimization/automatic.py:59 in _clone_loss
      4 B  1 × 4 B  loops/optimization/automatic.py:83 in from_training_step_output
      512.0 MiB  2 blocks allocated without a Python frame or observed operator (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 4 (allocated since the step-3 post-hook, still live at the step-4 optimizer post-hook, process-wide; covered): 2,050.0 MiB in 11 blocks
      1,536.0 MiB  6 × 256.0 MiB  plugins/io/async_plugin.py:115 in _clone_tensor
      2.0 MiB  1 × 2.0 MiB  fabric/utilities/apply_func.py:104 in batch_to
      4 B  1 × 4 B  loops/optimization/automatic.py:59 in _clone_loss
      4 B  1 × 4 B  loops/optimization/automatic.py:83 in from_training_step_output
      512.0 MiB  2 blocks allocated without a Python frame or observed operator (backward or native threads; C++ stacks are not recorded in a fixed window)
    Allocation sites, not holders: where the bytes were allocated, not what keeps them alive.
  GPU 0: peak 9,145,942,024 B; final 8,609,071,112 B
  Final categories: UNKNOWN=8,519,688 B, PARAMETER=2,684,354,560 B, OPTIMIZER_STATE=5,368,709,120 B, INPUT=2,097,152 B, GRADIENT=536,870,912 B, AUTOGRAD_DETAIL [unclassified backward; inferred]=8,519,680 B
  Step 2 category change: UNKNOWN +4 B, PARAMETER +536,870,912 B, OPTIMIZER_STATE +1,073,741,832 B
  Step 3 category change: UNKNOWN +4 B, PARAMETER +536,870,912 B, OPTIMIZER_STATE +1,073,741,832 B
  Step 4 category change: UNKNOWN +4 B, PARAMETER +536,870,912 B, OPTIMIZER_STATE +1,073,741,832 B
  Step 5 category change: UNKNOWN +4 B, PARAMETER +536,870,912 B, OPTIMIZER_STATE +1,073,741,832 B
  Process native aggregate (all devices, not per device): CUDA allocations=139, frees=102, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: measured
    GPU 0: 35 observed live storages; 8,592,031,752 B backing
    Full inventory: <capture>/training/process-142303-7d323caf8b83/live-storage.json
  Limitation: AUTOGRAD_DETAIL is inferred unclassified backward memory; it does not prove autograd-internal workspace or a memory leak.
  Details: <capture>/training/process-142303-7d323caf8b83/analysis.json
  (reported while the target was still training; the final report is written when it exits)
[...]
memsage · torch preflight · snapshot · process-142303-7d323caf8b83 · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
Step 2: OPTIMIZER_STATE attributed bytes rose 1,024.0 MiB (8 tensors, including 4 × 256.0 MiB); not seen leaving
OPTIMIZER_STATE in a later step comparison

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      8,722.3 MiB       at the peak: OPTIMIZER_STATE 5,120.0 MiB, PARAMETER 2,560.0 MiB, GRADIENT 512.0 MiB,
                                    AUTOGRAD_DETAIL 8.1 MiB, INPUT 2.0 MiB, UNKNOWN 520.1 MiB; highest categorized bytes
                                    at an analysed point on this device; devices are never summed

EVIDENCE  observed
  step change     up to step 2 · OPTIMIZER_STATE attributed bytes
                  +1,024.0 MiB      4 × 256.0 MiB (4 allocations), 1 × 0.031 MiB (1 allocation), 1 × 3.05e-05 MiB (1
                                    allocation) on GPU 0; 1 more size not shown; not seen leaving OPTIMIZER_STATE in a
                                    later step comparison
                                    listed tensors total 1,024.0 MiB; net change +1,024.0 MiB
  step change     steps 2 → 3 · OPTIMIZER_STATE attributed bytes
                  +1,024.0 MiB      4 × 256.0 MiB (4 allocations) on GPU 0, 2 × 3.81e-06 MiB (2 allocations) on device
                                    unknown; not seen leaving OPTIMIZER_STATE in a later step comparison
  allocation site step 2 · plugins/io/async_plugin.py:115 in _clone_tensor
                  1,536.0 MiB       6 × 256.0 MiB; allocated since the step-1 post-hook, still live at the step-2
                                    optimizer post-hook, process-wide; covered
  18 more recorded entries with --verbose

COVERAGE
  live storage cut inconclusive: target_exited_unsuccessfully
  categories partly inferred (autograd_detail_inferred); step changes use the categories as attributed
  allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3
  shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch scenario.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
AUTOGRAD_DETAIL is inferred unclassified backward memory; it does not prove autograd-internal workspace or a memory leak.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>/training
preflight: POTENTIAL LEAK
  Potential leak at li:266 in cpu: 256.0 MiB held only through reference cycles (256.0 MiB in 1 object(s) reclaimed by a forced collection at exit); the most common edge in the garbage at exit: tuple -> cell (x20) (pid 142303)
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 4 (rank 0): libcublas.so.12 16.3 MiB.
      Where it was allocated:
        libcublas.so.12 8.1 MiB in 3 allocations (no symbols) [from lightning-async-checkpoint-gpu-clone/scenario.py:93 in main.<locals>.Model.training_step]
        libcublas.so.12 8.1 MiB in 3 allocations (no symbols)
      Checked over 4 steps (4 microsteps, 6.0 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 4 steps (4 microsteps, 6.0 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (4 in all, 0.36 s per process); those steps ran with this memory freed
  [skip] 2 checks not decided (why: --json): Requested optimizations that did not run; Parameters the optimizer never changed
preflight advisory reports: <capture>
capture: 1 + 0 processes, 1295.3 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `1,536.0 MiB  6 × 256.0 MiB  plugins/io/async_plugin.py:115 in _clone_tensor`, in steps 2, 3 and 4, each `still live at the step-N optimizer post-hook`: one checkpoint snapshot per step, made on the GPU and outliving the step.
- `Step 2: OPTIMIZER_STATE attributed bytes rose 1,024.0 MiB ... not seen leaving OPTIMIZER_STATE`: the snapshots are counted as optimizer state, so the headline reads as optimizer state growing.
- `GPU 0 peak      8,722.3 MiB       at the peak: OPTIMIZER_STATE 5,120.0 MiB, PARAMETER 2,560.0 MiB`: against 1,024 MiB of real Adam state and 512 MiB of weights; the window's peak is four pending snapshots (2,066.3 MiB + 4 × 1,536.0 MiB, plus the step's temporaries).
- No `peak copy` line: correct, since the optimizer writes each snapshot's source in place at the next step.
- `preflight: POTENTIAL LEAK` (256.0 MiB of host memory held through reference cycles at exit): not part of this problem.

### How MemSage points to the problem

The report shows a 1,536.0 MiB allocation made in Lightning's `_clone_tensor` at each step and still
alive a step later, while the window's peak grows. A user sees that checkpoint snapshots, not the
training itself, are piling up on the GPU, and that each is a full checkpoint's worth of tensors. That
leads to the asynchronous writer holding its GPU snapshots until it saves them, and to the upstream fix
of making the snapshot in host memory.

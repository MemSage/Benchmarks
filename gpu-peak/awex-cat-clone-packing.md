# Awex: `torch.cat(...).clone()` packs every weight group twice

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | Awex `bae15925` (2026-09-29, after v0.9.0; `awex.util.tensor_util`), PyTorch 2.9.1+cu128 |
| Upstream report | [inclusionAI/Awex#128](https://github.com/inclusionAI/Awex/issues/128), part 2 ("Redundant clone increases peak device memory and copies"), open |
| Fix / control | [PR #129](https://github.com/inclusionAI/Awex/pull/129), open (head `fdcf85d2`), drops the clone together with part 1's change. The control deletes only the two `.clone()` calls |
| MemSage status | Reported |

### Summary

Awex packs a trainer's weights into contiguous groups for the inference side. Both group-finalization
paths build the group with `torch.cat(...)` and then call `.clone()` on the result. `torch.cat` already
returns new storage, so the clone adds a second group-sized allocation and isolates nothing; while it
is made, the `cat` output and its copy are both live, so the packing's peak is twice the packed bytes.
In the issue's measurement the packing peaks 512 MiB above its inputs instead of 256 MiB; in a training
loop the process peak is 3,089.2 MiB against 2,066.2 MiB with the clone removed.

### Root cause

In `group_tensors_by_shape_and_dtype`, both finalization sites do:

```python
torch.cat([...], dim=0).clone()
```

The `cat` output is independent of its inputs, so the clone only doubles the allocation. The `cat`
output is freed when the clone returns; the extra memory exists only during finalization, but it sets
the peak. Part 1 of the issue (a group can exceed `max_tensor_size`) is out of scope here: the packed
totals are below the 5 GiB default, so each packing is one group.

### Reproduction

- The issue's measurement: two contiguous 128 MiB fp32 CUDA tensors packed by Awex and by `torch.cat`
  alone; CUDA peak above the live inputs. Run without MemSage only.
- A training loop in the shape Awex serves: 16 bias-free `Linear(4096, 4096)` layers (1 GiB fp32),
  batch 64, 8 SGD steps; after each step the weights are packed with the pinned Awex, read once (a
  checksum, in place of the transfer) and dropped. SGD keeps the packing, not backward, as the bug's
  peak.
- Bug: Awex `bae15925`. Fixed: the same with `.clone()` deleted at both sites.
- Deviations: the issue measured on an NVIDIA L20X with torch 2.9.1+cu129; the workload is not a full
  Awex weight sync (no inference engine, CUDA IPC or NCCL), only Awex's packing function.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.99.02; torch 2.9.1+cu128,
  Triton 3.5.1, CPython 3.12.8. Recorded 2026-11-29.

### Measured impact

Measured without MemSage.

| | Bug | Fixed (clone removed) |
|---|---|---|
| Issue's measurement: packing peak above inputs | 536,870,912 B (512 MiB) | 268,435,456 B (256 MiB) |
| Issue's measurement: `torch.cat` alone | 268,435,456 B | 268,435,456 B |
| Packed output | equal to `torch.cat` of the inputs | the same |
| Training loop: process CUDA peak | 3,239,313,408 B (3,089.2 MiB) | 2,166,621,184 B (2,066.2 MiB) |
| Live between steps | 1,091,829,760 B | 1,091,829,760 B |
| Packed bytes per sync | 1,073,741,824 B | 1,073,741,824 B |

The bug's peak is the live memory plus the `cat` output and its clone, to the byte. With the fix the
peak drops by 1,072,692,224 B and moves to backward.

### Limitations

- One group per packing; with several groups the peak is the earlier groups' outputs plus 2 x the
  current group.
- The control deletes the clone only; PR #129's own change also covers part 1 of the issue.

## Part 2: MemSage report

### Verdict

**Reported.** One `memsage preflight --torch --gpu-capture` run of the bug's training loop showed
`peak copy aten::clone`, 1,024.0 MiB, at the run's GPU peak: a whole clone of a tensor also live at
the peak, neither written in place while the clone lived. That is the redundant group copy, and its
size is the packed group. MemSage gives it as evidence to review, not as a finding: the verdict is
`no findings`. It runs on a development build.

### How it was run

`memsage preflight --torch --gpu-capture` of the bug arm, once, 2026-11-29 (UTC), on a MemSage
development build (`fa631ba8`), before the change that adds the `duplicate` peak-copy kind merged that
day. `memsage run` was not run. An earlier launch the same day captured nothing because the runtime
lacked a MemSage dependency; it is not a result.

| | |
|---|---|
| MemSage build | `fa631ba8` (development build, 1.0.0) |
| Python | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 |
| Libraries | Awex `bae15925`, Triton 3.5.1 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

Not run for this case.

### memsage preflight report

`memsage preflight --torch --gpu-capture` on development build `fa631ba8`, launched 2026-11-29 (UTC). The text is the preflight command's own output (paths shortened; lines printed by the workload itself cut as `[...]`).

```text
[...]
preflight: recording until the target exits, 5 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
GPU preflight process-128778-93e7c26741d9: inconclusive autograd_detail_inferred
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3 shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
    note: coverage assumes memsage's allocator-history settings stayed in place between boundaries
    note: another thread allocating during a snapshot can move a block to the next step
    Step 1 (allocated since the recording started before the first optimizer step, still live at the step-1 optimizer post-hook, process-wide; partial from arming): 1,040.6 MiB in 22 blocks
      8.1 MiB  1 × 8.1 MiB  peak/awex-cat-clone-packing/train_sync.py:54 in main
      320 KiB  4 blocks, most often 64 KiB (3 of them)  peak/awex-cat-clone-packing/train_sync.py:55 in main
      1,032.1 MiB  17 blocks allocated without a Python frame or observed operator (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 2 (allocated since the step-1 post-hook, still live at the step-2 optimizer post-hook, process-wide; covered): 1,024.0 MiB in 16 blocks
      1,024.0 MiB  16 blocks allocated without a Python frame or observed operator (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 3 (allocated since the step-2 post-hook, still live at the step-3 optimizer post-hook, process-wide; covered): 1,024.0 MiB in 16 blocks
      1,024.0 MiB  16 blocks allocated without a Python frame or observed operator (backward or native threads; C++ stacks are not recorded in a fixed window)
    Allocation sites, not holders: where the bytes were allocated, not what keeps them alive.
  GPU 0: peak 3,239,641,088 B; final 2,165,899,264 B
  Final categories: UNKNOWN=8,847,360 B, PARAMETER=1,073,741,824 B, INPUT=1,048,576 B, GRADIENT=1,073,741,824 B, AUTOGRAD_DETAIL [unclassified backward; inferred]=8,519,680 B
  4 more step comparisons in analysis.json (analysis.increments)
  Process native aggregate (all devices, not per device): CUDA allocations=340, frees=301, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: measured
    GPU 0: 37 observed live storages; 2,148,859,904 B backing
    Full inventory: <capture>/training/process-128778-93e7c26741d9/live-storage.json
  Limitation: AUTOGRAD_DETAIL is inferred unclassified backward memory; it does not prove autograd-internal workspace or a memory leak.
  Details: <capture>/training/process-128778-93e7c26741d9/analysis.json
  (reported while the target was still training; the final report is written when it exits)
memsage · torch preflight · snapshot · process-128778-93e7c26741d9 · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
No classified category (UNKNOWN excluded) changed by 154.5 MiB or more in any exported step comparison through step 5

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      3,089.6 MiB       at the peak: PARAMETER 3,072.0 MiB, AUTOGRAD_DETAIL 8.1 MiB, INPUT 1.0 MiB, UNKNOWN
                                    8.4 MiB; highest categorized bytes at an analysed point on this device; devices are
                                    never summed

EVIDENCE  observed
  allocation site step 1 · peak/awex-cat-clone-packing/train_sync.py:54 in main
                  8.1 MiB (partial: partial from arming)
                                    1 × 8.1 MiB; allocated since the recording started before the first optimizer step,
                                    still live at the step-1 optimizer post-hook, process-wide; partial from arming
  copy check      step 1 · 32 × 64.0 MiB storages on GPU 0
                  2,048.0 MiB       verified at step 1 (all 32 hashed): 32 distinct contents (not confirmed as copies)
                                    (not linked to a step change)
  peak copy       aten::clone
                  1,024.0 MiB       GPU 0 peak: 1 copy of tensors also live at the peak (1,024.0 MiB of 3,089.6 MiB)
                                    a whole clone of a tensor also live at the peak, and neither was written in place
                                    while the clone lived; review whether it is needed: where the copy is only read, the
                                    tensor itself would do
  1 more recorded entries with --verbose

COVERAGE
  categories partly inferred (autograd_detail_inferred); step changes use the categories as attributed
  allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3
  shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch train_sync.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
AUTOGRAD_DETAIL is inferred unclassified backward memory; it does not prove autograd-internal workspace or a memory leak.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>/training
preflight: no findings
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 4 (rank 0): libcublas.so.12 16.3 MiB.
      Where it was allocated:
        libcublas.so.12 8.1 MiB in 3 allocations (no symbols) [from awex-cat-clone-packing/train_sync.py:54 in main]
        libcublas.so.12 8.1 MiB in 3 allocations (no symbols)
      Checked over 4 steps (4 microsteps, 4.9 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 4 steps (4 microsteps, 4.9 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (4 in all, 0.20 s per process); those steps ran with this memory freed
  [skip] 2 checks not decided (why: --json): Requested optimizations that did not run; Parameters the optimizer never changed
preflight advisory reports: <capture>
capture: 1 + 0 processes, 1123.8 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `peak copy       aten::clone` / `1,024.0 MiB`: a 1 GiB clone live at the peak, the size of the packed group; `memsage report --json` records one group of kind `duplicate`, no module, 1,073,741,824 B.
- `a whole clone of a tensor also live at the peak, and neither was written in place while the clone lived`: the clone is only read, so the `cat` output itself would do.
- `GPU 0 peak      3,089.6 MiB       at the peak: PARAMETER 3,072.0 MiB`: the weights, the `cat` output and its clone are all counted as PARAMETER, since all are built from the parameters (`GPU 0: peak 3,239,641,088 B`, the workload's own `max_memory_allocated()` to the byte).
- `copy check      step 1 · 32 × 64.0 MiB storages`: the weights and their gradients, steady storages, not this clone.
- `preflight: no findings`: the clone is evidence, not a finding.

### How MemSage points to the problem

The report says that at the peak there is a 1 GiB clone of a tensor that is also live and that neither
is written while both exist, and suggests using the tensor itself. It names no module or line: the
clone is called inside Awex's function, not in a module. 1 GiB is the packed group, so a user looks
for a clone of the packed weights and finds `torch.cat(...).clone()` in Awex's packing: since `cat`
already returns new storage, dropping `.clone()` is the fix, as in PR #129.

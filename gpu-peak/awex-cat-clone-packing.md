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
`no findings`. Only the bug was run under MemSage, on a development build.

### How it was run

`memsage preflight --torch --gpu-capture` of the bug arm, once, 2026-11-29, on a MemSage development
build (`fa631ba8`), before the change that adds the `duplicate` peak-copy kind merged that day. The
fixed arm was not run under MemSage, and `memsage run` was not run.

| | |
|---|---|
| MemSage build | `fa631ba8` (development build, 1.0.0) |
| Python | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 |
| Libraries | Awex `bae15925`, Triton 3.5.1 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### What MemSage reported on the bug

```text
NO VERDICT  fixed --steps window
GPU MEMORY
  GPU 0 peak      3,089.6 MiB       at the peak: PARAMETER 3,072.0 MiB, AUTOGRAD_DETAIL 8.1 MiB, INPUT 1.0 MiB, UNKNOWN
                                    8.4 MiB
EVIDENCE  observed
  peak copy       aten::clone
                  1,024.0 MiB       GPU 0 peak: 1 copy of tensors also live at the peak (1,024.0 MiB of 3,089.6 MiB)
                                    a whole clone of a tensor also live at the peak, and neither was written in place
                                    while the clone lived; review whether it is needed: where the copy is only read, the
                                    tensor itself would do
```

- The JSON report has one peak-copy group: operator `aten::clone`, kind `duplicate`, no module,
  1,073,741,824 B, 1 allocation, at a peak of 3,239,641,088 B. The workload's own
  `max_memory_allocated()` in the same run was the same, to the byte.
- The peak's categories call the weights, the `cat` output and the clone PARAMETER (3,072.0 MiB),
  since all are built from the parameters.
- The report also lists a `copy check` of 32 x 64 MiB storages at step 1 (the weights and their
  gradients), which is about steady storages, not this clone.

### How MemSage points to the problem

The report says that at the peak there is a 1 GiB clone of a tensor that is also live and that neither
is written while both exist, and suggests using the tensor itself. 1 GiB is the packed group, so a user
looks for a clone of the packed weights and finds `torch.cat(...).clone()` in Awex's packing: since
`cat` already returns new storage, dropping `.clone()` is the fix, as in PR #129.

### Control

Not run under MemSage. The fixed arm was measured only without MemSage (2,066.2 MiB peak).

### What the report does and does not say

- It names the operator, size and moment of the redundant copy, at the exact peak.
- It does not name a module or a line: the clone is called inside Awex's function, not in a module,
  so it is shown only as `aten::clone`.
- It is evidence, not a finding: verdicts are `preflight: no findings` and `NO VERDICT  fixed --steps
  window`.

### Verification record

| Run | Launches | Outcome |
|---|---|---|
| Bug arm without MemSage | 1 | reproduced: 2 x the group above the inputs; process peak = live + 2 x packed |
| Fixed arm without MemSage | 1 | clean: 1 x the group; peak 1,072,692,224 B lower |
| Bug under `preflight --torch --gpu-capture` (build `fa631ba8`) | 1 | `peak copy aten::clone 1,024.0 MiB` at the run's peak |
| Fixed arm under MemSage | 0 | not run |

An earlier MemSage run the same day captured nothing because the runtime lacked a MemSage dependency;
it is not a result. After review the fix patch was reduced to deleting the two `.clone()` calls; the
reproduction was rerun without MemSage with the same figures to the byte.

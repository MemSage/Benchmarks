# diffusers: Wan2.2 VAE residual blocks clone their input for nothing

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | diffusers `08d69774` (`AutoencoderKLWan`), PyTorch 2.9.1+cu128 |
| Upstream report | [huggingface/diffusers#15040](https://github.com/huggingface/diffusers/issues/15040), open; the bug is still on diffusers `main` (`ffd56646`, 2026-11-28) |
| Fix / control | [PR #15029](https://github.com/huggingface/diffusers/pull/15029) (`x_copy = x` at the four sites), closed without merging on 2026-11-07; the fixed tree is its head commit `c8523c83` |
| MemSage status | Reported |

### Summary

diffusers' Wan2.2 VAE residual blocks start with `x_copy = x.clone()` and read the copy only once, in the
shortcut at the end. Nothing in between writes `x` in place, so the clone protects nothing; it keeps a
second activation-sized buffer alive for the whole block, next to `x`, which the caller still holds.
In a random-weight decode of 21×480×832 fp32 the peak is 11,411.3 MiB against 10,629.3 MiB with the
fix (782.0 MiB, 6.9% lower), with bitwise identical frames.

### Root cause

`WanResidualDownBlock.forward` and `WanResidualUpBlock.forward` in `autoencoder_kl_wan.py`, and their
copies `QwenImage21ResidualDownBlock` and `QwenImage21ResidualUpBlock` in
`autoencoder_kl_qwenimage21.py`, begin with:

```python
x_copy = x.clone()
```

`x_copy` is read only by `self.avg_shortcut(x_copy)` at the end of the block. The fix replaces the
line with `x_copy = x`. The `feat_cache[idx] = x.clone()` calls in the same files keep a copy in a
cache that outlives the call; they are legitimate and unchanged.

The issue measured released weights on an A100-80GB with torch 2.10: Wan2.2 decode 121×704×1280 fp32
21.94 vs 20.22 GiB, bf16 12.71 vs 11.85 GiB; Qwen-Image-2.1 decode 2048² bf16 26.87 vs 24.62 GiB.

### Reproduction

- `AutoencoderKLWan` built from the Wan2.2-TI2V-5B VAE config (`is_residual: true`) with random weights
  (seed 0); random latents decoded under `torch.no_grad()`: `vae.decode(latents).sample`, 21 frames at
  480×832 in fp32.
- Bug: diffusers `08d69774` (the PR's parent). Fixed: PR #15029's head.
- Deviations: random weights (the clone's size does not depend on them); a smaller fp32 shape and
  torch 2.9.1 instead of the report's shapes and torch 2.10, because at the report's bf16 shape a
  `Conv3d` request sets the peak and both trees run out of memory; Wan2.2 only.
- A short decoder fine-tuning loop does not show the bug (13,494.9 vs 13,496.4 MiB): its peak is in
  backward or the optimizer step, when the clone is gone. So the measured run is the issue's decode.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.99.02; torch 2.9.1+cu128,
  Triton 3.5.1, CPython 3.12.8.

### Measured impact

Measured without MemSage.

| Tree | Peak allocated | Frames sha256 |
|---|---:|---|
| Bug (`08d6977`) | 11,965,664,768 B (11,411.3 MiB) | `9b2af866…` |
| Fixed (PR #15029) | 11,145,678,336 B (10,629.3 MiB) | `9b2af866…` |

The fix lowers the peak by 819,986,432 B (782.0 MiB, 6.9%).

### Limitations

- Random weights, a smaller shape than the report, one torch version, Wan2.2 only (the Qwen-Image-2.1
  blocks are patched but not run).
- The fix PR was closed unmerged; the fixed tree is its head commit.

## Part 2: MemSage report

### Verdict

**Reported.** One `memsage preflight --torch --gpu-capture` run of the bug decode named the redundant
copy at the GPU peak: `peak copy aten::clone in WanResidualUpBlock`, 780.0 MiB of the 11,400.3 MiB peak,
a whole clone of a tensor also live at the peak, with neither written in place while the clone lived.
MemSage gives this as evidence to review, not as a finding: its verdict is `no findings`. It runs on
a development build.

### How it was run

`memsage preflight --torch --gpu-capture` of the bug decode, one launch, 2026-11-29 (UTC), then
`memsage report --json` on the capture. Run on a MemSage development build (`fa631ba8`), before the
change that adds the `duplicate` peak-copy kind merged on 2026-11-29; before that change `aten::clone`
was not a peak-copy kind at all. `memsage run` was not run.

| | |
|---|---|
| MemSage build | `fa631ba8` (development build, MemScope analysis) |
| Python | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 |
| Libraries | diffusers `08d69774`, Triton 3.5.1 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

Not run for this case.

### memsage preflight report

`memsage preflight --torch --gpu-capture` on development build `fa631ba8`, launched 2026-11-29 (UTC). The text is the preflight command's own output (paths shortened; lines printed by the workload itself cut as `[...]`).

```text
preflight: recording until the target exits, 5 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
[...]
GPU preflight process-129271-aa38ca07d1fc: measured 
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites measured for 0 steps; of the 0 kept in the record: 0 covered, 0 partial from arming, 0 not covered; 0 shown, 0 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
    note: coverage assumes memsage's allocator-history settings stayed in place between boundaries
    note: another thread allocating during a snapshot can move a block to the next step
    Allocation sites, not holders: where the bytes were allocated, not what keeps them alive.
  GPU 0: peak 11,954,087,040 B; final 0 B
  Final categories: 
  Process native aggregate (all devices, not per device): CUDA allocations=2,974, frees=2,974, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: measured
    GPU 0: 0 observed live storages; 0 B backing
    Full inventory: <capture>/training/process-129271-aa38ca07d1fc/live-storage.json
  Details: <capture>/training/process-129271-aa38ca07d1fc/analysis.json
  (reported while the target was still training; the final report is written when it exits)
memsage · torch preflight · snapshot · process-129271-aa38ca07d1fc · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
Fewer than two analyzer snapshots; no step comparison

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      11,400.3 MiB      at the peak: ACTIVATION 7,511.5 MiB, PARAMETER 2,688.2 MiB, INTERMEDIATE 1,198.9
                                    MiB, INPUT 1.7 MiB; highest categorized bytes at an analysed point on this device;
                                    devices are never summed

EVIDENCE  observed
  peak copy       aten::clone in WanResidualUpBlock
                  780.0 MiB         GPU 0 peak: 1 copy of tensors also live at the peak (780.0 MiB of 11,400.3 MiB)
                                    a whole clone of a tensor also live at the peak, and neither was written in place
                                    while the clone lived; review whether it is needed: where the copy is only read, the
                                    tensor itself would do

COVERAGE
  step changes need at least two analyzer snapshots
  allocation sites measured for 0 steps; of the 0 kept in the record: 0 covered, 0 partial from arming, 0 not covered; 0
  shown, 0 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch workload.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>/training
preflight: no findings, but the model checks did not run
  Not checked: the model checks (LoRA setup, optimizer membership, update eligibility, phase memory, sharding, GPU sharing, requested optimizations, dead references, storage lifetimes, generation engine sleep, GPU memory outside the PyTorch allocator, parameter updates) — no model was bound: the program stepped no PyTorch optimizer on its main thread, ran no Hugging Face Trainer.train(), and did not call session.bind(...).
  [skip] GPU memory outside the PyTorch allocator
      GPU memory outside the PyTorch allocator could not be judged.
      Checked over 0 steps, to process exit.
      Not checked: GPU memory outside the PyTorch allocator — no model or optimizer was bound, so no step was observed.
      note: Each rank's evidence is in --json.
  [skip] 1 check not decided (why: --json): Parameters the optimizer never changed
preflight advisory reports: <capture>
capture: 1 + 0 processes, 2785.1 MiB peak (root), complete
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `peak copy       aten::clone in WanResidualUpBlock` / `780.0 MiB`: the redundant clone, its operator, module and size; `memsage report --json` records it as one group of kind `duplicate`, 817,889,280 B, 1 allocation.
- `a whole clone of a tensor also live at the peak, and neither was written in place while the clone lived`: the copy is only read, so the source would do.
- `GPU 0 peak      11,400.3 MiB`: the copy is live at the decode's peak (`GPU 0: peak 11,954,087,040 B`).
- `preflight: no findings, but the model checks did not run`: the clone is evidence, not a finding; no model or optimizer is bound in a decode.

### How MemSage points to the problem

The report names the operator (`aten::clone`), the module (`WanResidualUpBlock`) and the size of a
copy that is live at the peak next to its source, and says that neither was written while the copy
lived, so the source itself would do. A user opening the block's `forward` finds `x_copy = x.clone()`
read only by the shortcut, which is exactly the upstream fix: `x_copy = x`.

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
kind `duplicate`, a whole clone of a tensor also live at the peak, with neither written in place while
the clone lived. The 780.0 MiB is what the fix saves (782.0 MiB). MemSage gives this as evidence to
review, not as a finding: its verdict is `no findings`. Only the bug was run under MemSage, on a
development build.

### How it was run

`memsage preflight --torch --gpu-capture` of the bug decode, one launch, then `memsage report --json`.
Run on a MemSage development build (`fa631ba8`), before the change that adds the `duplicate` peak-copy
kind merged on 2026-11-29; before that change `aten::clone` was not a peak-copy kind at all. Neither
the build before it nor the merged build was run on this case.

| | |
|---|---|
| MemSage build | `fa631ba8` (development build, MemScope analysis) |
| Python | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 |
| Libraries | diffusers `08d69774`, Triton 3.5.1 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### What MemSage reported on the bug

```text
NO VERDICT  fixed --steps window
  GPU 0 peak      11,400.3 MiB      at the peak: ACTIVATION 7,511.5 MiB, PARAMETER 2,688.2 MiB, INTERMEDIATE 1,198.9
  peak copy       aten::clone in WanResidualUpBlock
                  780.0 MiB         GPU 0 peak: 1 copy of tensors also live at the peak (780.0 MiB of 11,400.3 MiB)
                                    a whole clone of a tensor also live at the peak, and neither was written in place
                                    while the clone lived; review whether it is needed: where the copy is only read, the
                                    tensor itself would do
```

- The JSON report has one peak-copy group: operator `aten::clone`, kind `duplicate`, module
  `WanResidualUpBlock`, 817,889,280 B, 1 allocation.
- MemSage's peak (the highest categorized bytes at an analysed point) is 11,954,087,040 B; the
  workload's own `max_memory_allocated` in a separate run without MemSage is 0.1% higher.
- The report ends `preflight: no findings, but the model checks did not run` (no model or optimizer is
  bound; the decode takes no optimizer step).

### How MemSage points to the problem

The report names the operator (`aten::clone`), the module (`WanResidualUpBlock`) and the size of a
copy that is live at the peak next to its source, and says that neither was written while the copy
lived, so the source itself would do. A user opening the block's `forward` finds `x_copy = x.clone()`
read only by the shortcut, which is exactly the upstream fix: `x_copy = x`.

### Control

Not run. The fixed tree was not run under MemSage, so there is no MemSage result showing the evidence
disappears with the fix.

### What the report does and does not say

- It names the copy, its module and its size at the peak, and tells the user to review whether it is
  needed.
- It is a review prompt, not a finding; the verdict is `no findings`.
- It does not name the source line; the module is the pointer.
- Not run: the fixed tree, `memsage run`, other torch versions, the report's shapes and released
  weights, Qwen-Image-2.1.

### Verification record

| Run | Launches | Outcome |
|---|---|---|
| Bug and fixed tree without MemSage | - | reproduced: 782.0 MiB lower with the fix, identical frames |
| Bug under `preflight --torch --gpu-capture` (build `fa631ba8`) | 1 | `aten::clone in WanResidualUpBlock`, 780.0 MiB, `duplicate`, shown as evidence |
| Fixed tree under MemSage | 0 | not run |

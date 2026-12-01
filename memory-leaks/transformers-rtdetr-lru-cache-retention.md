# Transformers RT-DETR v2: an `lru_cache` keyed on `self` keeps every model alive after `del`

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | Hugging Face transformers 5.8.0.dev0 at commit `c1bcac7a` (the fix's parent; release v5.8.1 has the bug), RT-DETR v2; PyTorch 2.11.0+cu130 |
| Upstream report | [huggingface/transformers#45412](https://github.com/huggingface/transformers/issues/45412), "RT-DETR models do not release memory when deleted / garbage-collected"; fixed |
| Fix / control | [PR #45922](https://github.com/huggingface/transformers/pull/45922), squash-merged as `3ef27812` (2026-05-15), released in v5.9.0. The control is commit `3ef27812` built from source |
| MemSage status | Reported |

### Summary

RT-DETR v2 decorates two methods with transformers' `compile_compatible_method_lru_cache(maxsize=32)`,
a single module-level `functools.lru_cache` shared by every instance. Because the methods take
`self`, each cache key holds the model. After `del model` and `gc.collect()`, every RT-DETR v2 model
that ran a forward stays alive with all its weights until 32 newer entries evict it. In the
reproduction, each create/use/delete cycle leaves one more inner model alive: live tensor memory
grows by the 171,436,952 B of weights plus 552,400 B of cached results per cycle (+1,969.3 MiB after
12 cycles). The fixed commit retains nothing.

### Root cause

In `modeling_rt_detr_v2.py` at `c1bcac7a`:

```python
@compile_compatible_method_lru_cache(maxsize=32)
def generate_anchors(self, spatial_shapes=None, grid_size=0.05, device="cpu", dtype=torch.float32): ...
```

`RTDetrV2Model.generate_anchors` and `RTDetrV2SinePositionEmbedding.forward` are both decorated. Each
call stores `(self, args...) -> result` in a cache shared by all instances; the key's `self` is the
inner `RTDetrV2Model`, which owns all the weights. The fix moves the computations into
`@staticmethod` helpers whose keys contain only shapes, sizes, device and dtype.

### Reproduction

- `RTDetrV2ForObjectDetection(RTDetrV2Config())`, random weights (42,731,082 parameters and buffers =
  171,436,952 B), on CUDA; input `randn(1, 3, 640, 640)`. Each cycle: build, use, `del`,
  `gc.collect()`; weak references and allocator statistics measured after every cycle.
- Arms: eval forward (12 cycles); no forward (negative control); 40 cycles (past the 32-entry
  capacity); construction with `anchor_image_size` set; one AdamW training step per cycle (used for
  the MemSage runs).
- Deviations: a randomly initialised model from the default config instead of the pretrained
  `PekingU/rtdetr_v2_r18vd`; create/delete loops stand in for the reporter's load/delete pattern.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), CPython 3.12.15, torch 2.11.0+cu130.

### Measured impact

Without MemSage (2026-10-28), 22-run matrix, all valid, identical across repetitions:

| Arm | Bug: inner models alive after cycle k | Bug: live tensor bytes per cycle | Fixed |
|---|---|---|---|
| Eval forward, 12 cycles (x3) | k | +171,436,952 + 552,400 B | 0 alive, +0 B |
| Training step, 12 cycles (x3) | k | +171,436,952 + 552,400 B | 0 alive, +0 B |
| No forward (x3) | 0 | 0 B | same |
| 40 cycles | min(k, 32) | as above up to k = 32, then 0 B (oldest evicted) | 0 alive |

After 12 cycles the bug holds +1,969.3 MiB of live tensors (5,249.7 MiB with 32 retained models), and
about 2.0 GB stays reserved after `empty_cache()`; fixed runs fall to 20-46 MiB reserved.

### Limitations

- Random weights, default config; one host, one GPU. The fix changes 43 files (the same pattern in
  other vision models); only RT-DETR v2 is judged.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported CUDA allocated bytes growing 165.7 MiB per step over
steps 3-7, 163.5 MiB of it allocated at transformers' `modeling_utils.py:3679` (`to`), the move of
each model's weights to the GPU. `memsage preflight --torch` reported a `POTENTIAL LEAK` of
170.9 MiB per step at the same line. Neither names the cache that keeps the models alive.

### How it was run

One run of the bug per mode, on the training-step arm (build, one AdamW step, delete, per step).

| | `run --torch` | `preflight --torch` |
|---|---|---|
| MemSage build | `f686ae99` (2026-11-25) | a MemSage development build of 2026-11-25 |
| Python | CPython 3.12.15 | CPython 3.12 (patch version not recorded) |
| PyTorch | 2.11.0+cu130 | 2.11.0+cu130 |
| Libraries | transformers at `c1bcac7a` | same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

### What MemSage reported on the bug

- `run --torch` (`f686ae99`): CUDA allocated bytes grew 165.7 MiB per step over steps 3-7, 163.5 MiB
  of it at `modeling_utils.py:3679` (`to`).
- `preflight --torch`: `POTENTIAL LEAK`, 170.9 MiB per step at `modeling_utils.py:3679`.
- On 2026-10-28 (`run --torch`, MemSage build `03cf9a6a`, 3 bug runs): growth opened at step 7,
  174,166,732 B per step, R² 1.00; the top surviving site was `modeling_utils.py:3679 to` with exactly
  171,436,952 B in 770 blocks (one model's parameters and buffers), plus
  `modeling_rt_detr_v2.py:1445 generate_anchors` (134,400 B) and
  `:1003 build_2d_sinusoidal_position_embedding` (409,600 B), the cache's own result tensors. The
  holder pass inspected 32 surviving blocks and named no root.

### How MemSage points to the problem

The report shows that, step after step, an amount equal to a whole model's weights survives, and
that it was allocated where the model is moved to the GPU. A user who deletes the model each step
sees that the deleted models are still alive. The earlier reports also list RT-DETR's
`generate_anchors` and position-embedding results among the survivors, which points at the cached
methods; checking their decorator shows an `lru_cache` keyed on `self`. Clearing that cache, or
upgrading to a transformers release with PR #45922, releases the models.

### Control

Not rerun on the 2026-11-25 builds. On 2026-10-28 (MemSage build `03cf9a6a`, `run --torch`), the fixed
commit was `no_sustained_growth` in 3 of 3 runs (6 windows, steps 3-12).

### What the report does and does not say

- It gives the per-step size of the retained memory and where it was allocated, with exact bytes.
- It does not name the holder: the model is reachable only through the cache's dict key, which the
  holder search does not traverse.
- The site is transformers' `PreTrainedModel.to`, not the user's line that builds the model.

### Verification record

| Date | Build | Run | Outcome |
|---|---|---|---|
| 2026-10-28 | none | 22-run matrix | 22/22 valid, reproduced |
| 2026-10-28 | `03cf9a6a` | `run --torch`, bug x3, fixed x3 | bug growth 3/3 at `modeling_utils.py:3679`; fixed no growth 3/3 |
| 2026-11-25 | `f686ae99` | `run --torch`, bug x1 | 165.7 MiB/step, 163.5 MiB at `modeling_utils.py:3679` |
| 2026-11-25 | development build | `preflight --torch`, bug x1 | `POTENTIAL LEAK`, 170.9 MiB/step |

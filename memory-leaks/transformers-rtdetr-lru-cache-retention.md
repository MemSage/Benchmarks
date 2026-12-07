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
grows by the 171,436,952 B of weights plus 552,400 B of cached results per cycle, plus a one-time
1 MiB (1,048,576 B) in the first cycle (+1,969.3 MiB after 12 cycles). The fixed commit retains nothing.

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

After 12 cycles the bug holds +1,969.3 MiB of live tensors (5,249.7 MiB with 32 retained models), which
includes a one-time 1 MiB allocated in the first cycle, and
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

One run of the bug per mode on the training-step arm (A5: build, one AdamW step, delete, per step)
under the case's pacing wrapper, 5 s per step: `run` on 2026-12-04 with 14 steps, `preflight` on
2026-11-25 with the case's 12.

`run` used a copy of the case's `w0_rtdetr.py` with arm A5's count raised from 12 to 14, nothing else
changed. In a 12-step run the growth can be confirmed too late: in the 12-step `run` of the same day,
MemSage's request to record the allocations was deferred, and the program ended one step before the
surviving allocations were confirmed, so that report names no allocation site
(`surviving unavailable allocation sites failed`).

| | `run --torch --no-live` | `preflight --torch` |
|---|---|---|
| MemSage build | a development build of 2026-12-04; the report was rendered with a development build of the same day | a MemSage development build of 2026-11-25 |
| Python | CPython 3.12.15 | CPython 3.12 (patch version not recorded) |
| PyTorch | 2.11.0+cu130 | 2.11.0+cu130 |
| Libraries | transformers at `c1bcac7a` | same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

### memsage run report

`memsage run --torch --no-live`, 2026-12-04, 14 steps, rendered afterwards with `memsage report`.

```text
memsage · torch · overhead not measured   holder pass paused 580 ms, collector 20.5 ms CPU/s, peak RSS 82.9 MiB
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH  outside-allocator memory not judged (reserved changing)
CUDA allocated bytes grew 165.7 MiB per step over steps 3-7

IMPACT
  growth          165.7 MiB/step    rise in allocated bytes per step, at the optimizer post-hook, steps 3-7, R² 1.00
  not freed       164.0 MiB         773 blocks allocated in step 9, not freed by step 10
  growth share    101%              of the 162.0 MiB growth in step 9 (not freed ÷ growth)

CPU MEMORY
  host peak       2,224.1 MiB       highest resident memory of the training process
  process peak    2,224.1 MiB       pid 125333's own highest resident memory (the kernel's high-water mark, VmHWM); it
                                    ended without its last result (killed, or its connection lost); read from the record
                                    it left; 115.4 MiB in big blocks were live when it stopped
  peak sampled    2,224.1 MiB       highest RSS sampled at an allocation or a big block's free, 0 MiB below the
                                    high-water mark; running then: get_objects (memsage/gc_safe.py:23) ← …
  big at peak     150.0 MiB         blocks of 16.0 MiB or more live at the sampled peak: 51.5 MiB at Tensor.__rpow__
                                    (torch/_tensor.py:1155) ← build_2d_sinusoidal_position_embedding
                                    (rt_detr_v2/modeling_rt_detr_v2.py:989) ← …; 43.9 MiB at _multi_tensor_adam
                                    (torch/optim/adam.py:791) ← <module> (w14/w0_rtdetr.py:89) ← …; 34.7 MiB at
                                    batch_norm (torch/nn/functional.py:2846) ← RTDetrV2Model.forward
                                    (rt_detr_v2/modeling_rt_detr_v2.py:1502) ← …
  big allocations 390.0 MiB         10 blocks of 16.0 MiB or more, by Python stack: 260.0 MiB in 4 at
                                    LiveFacts.attach_cuda (bridge/live_facts.py:2341) ← …; 51.5 MiB in 2 at
                                    Tensor.__rpow__ (torch/_tensor.py:1155) ← build_2d_sinusoidal_position_embedding
                                    (rt_detr_v2/modeling_rt_detr_v2.py:989) ← …; 43.9 MiB in 2 at _multi_tensor_adam
                                    (torch/optim/adam.py:791) ← <module> (w14/w0_rtdetr.py:89) ← …

GPU MEMORY
  GPU peak        3,118.3 MiB       highest allocated bytes observed during recorded step 14; includes the in-step
                                    maximum
  allocator peak  3,118.3 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   3,408.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  3,069.6 MiB       tracked requested bytes; step 14 in forward; steady 1,265.3 MiB in forward (steps
                                    2-3), +1,804.2 MiB; startup 924.8 MiB in backward; 11 later steps 10% above the
                                    steady peak or in another phase; batches during step 14 unknown (no batch from a
                                    DataLoader was seen); peak moved 1 times, last backward -> forward at step 2; usage
                                    layer (matched by order): live through step 3 2,318.2 MiB, held across steps 49.5
                                    MiB, periodic transient 690.0 MiB; taken at 3,057.7 MiB, 11.8 MiB below the tracked
                                    peak
    PARAMETER     2,282.1 MiB       74% of the peak
    ACTIVATION    734.3 MiB         24% of the peak
    call site     2,282.1 MiB       PreTrainedModel.to:3679 <- <module>:72 <- <module>:23; PARAMETER; 74% of the peak;
                                    copy at 3,057.7 MiB, 11.8 MiB below the peak
    call site     171.9 MiB         relu:1723 (torch) <- RTDetrResNetBottleNeckLayer.forward:230 <-
                                    RTDetrResNetStage.forward:267 <-; ACTIVATION; 6% of the peak
    call site     102.3 MiB         relu:1723 (torch) <- RTDetrResNetConvLayer.forward:67 <-
                                    RTDetrResNetBottleNeckLayer.forward:227; ACTIVATION; 3% of the peak
    call site     58.6 MiB          Conv2d._conv_forward:548 (torch) <- RTDetrV2ConvNormLayer.forward:835 <-
                                    RTDetrV2RepVggBlock.for; ACTIVATION; 2% of the peak
    call site     50.0 MiB          relu:1723 (torch) <- RTDetrResNetConvLayer.forward:67 <-
                                    RTDetrResNetEmbeddings.forward:112 <- R; ACTIVATION; 2% of the peak
    call site     49.2 MiB          Linear.forward:134 (torch) <- RTDetrV2MultiscaleDeformableAttention.forward:190 <-
                                    RTDetrV2Decod; ACTIVATION; 2% of the peak
    other sites   343.6 MiB         11% of the peak
  cuda:0 allocator at peak
                  3,408.0 MiB       reserved; read at the boundary after step 14; allocated 2,911.2 MiB, active 2,911.2
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 496.8 MiB:
                                    66.8 MiB in split blocks, 430.0 MiB other; outside the allocator unavailable (no
                                    target process sample)
  cuda:0 outside the allocator
                  unavailable (reserved changing)
                                    outside the allocator: not judged (reserved changing)
  cuda:0 outside the step
                  929.2 MiB         tracked requested bytes, not in the step peaks; setup 929.2 MiB (until the first
                                    training signal; includes step 1's forward)
    ACTIVATION    731.3 MiB         79% of setup's peak
    PARAMETER     163.0 MiB         18% of setup's peak
    TEMPORARY     26.2 MiB          3% of setup's peak
    call site     171.9 MiB         relu:1723 (torch) <- RTDetrResNetBottleNeckLayer.forward:230 <-
                                    RTDetrResNetStage.forward:267 <-; ACTIVATION; 18% of setup's peak; from step 1's
                                    startup record (setup's peak)
    call site     163.0 MiB         PreTrainedModel.to:3679 <- <module>:72 <- <module>:23; PARAMETER; 18% of setup's
                                    peak
    call site     102.3 MiB         relu:1723 (torch) <- RTDetrResNetConvLayer.forward:67 <-
                                    RTDetrResNetBottleNeckLayer.forward:227; ACTIVATION; 11% of setup's peak
    call site     58.6 MiB          Conv2d._conv_forward:548 (torch) <- RTDetrV2ConvNormLayer.forward:835 <-
                                    RTDetrV2RepVggBlock.for; ACTIVATION; 6% of setup's peak
    call site     50.0 MiB          relu:1723 (torch) <- RTDetrResNetConvLayer.forward:67 <-
                                    RTDetrResNetEmbeddings.forward:112 <- R; ACTIVATION; 5% of setup's peak
    call site     49.2 MiB          Linear.forward:134 (torch) <- RTDetrV2MultiscaleDeformableAttention.forward:190 <-
                                    RTDetrV2Decod; ACTIVATION; 5% of setup's peak
    call site     24.6 MiB          multi_scale_deformable_attention_v2:111 <-
                                    RTDetrV2MultiscaleDeformableAttention.forward:220 <- ; ACTIVATION; 3% of setup's
                                    peak
    call site     23.4 MiB          RTDetrV2RepVggBlock.forward:925 <- RTDetrV2CSPRepLayer.forward:953 <-
                                    RTDetrV2HybridEncoder.forw; ACTIVATION; 3% of setup's peak
    call site     19.5 MiB          silu:2397 (torch) <- SiLUActivation.forward:103 <- RTDetrV2RepVggBlock.forward:926
                                    <- RTDetrV2CS; ACTIVATION; 2% of setup's peak
    call site     18.8 MiB          _max_pool2d:835 (torch) <- RTDetrResNetEmbeddings.forward:113 <-
                                    RTDetrResNetBackbone.forward:40; ACTIVATION; 2% of setup's peak
    other sites   247.8 MiB         27% of setup's peak
  GPU peak baseline
                  built             built at step 2: 6,502 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 90.3%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

EVIDENCE  observed
  allocation site bug/transformers/modeling_utils.py:3679 to
                  163.5 MiB/step    770 blocks
  2 more recorded entries with --verbose; only the top recorded sites are kept

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `CUDA allocated bytes grew 165.7 MiB per step over steps 3-7` (`R² 1.00`), `773 blocks allocated in
  step 9, not freed by step 10`: about one model's worth of tensors survives each step.
- `allocation site bug/transformers/modeling_utils.py:3679 to`, `163.5 MiB/step`, `770 blocks`: the
  surviving bytes are the weights moved to the GPU.
- `call site 2,282.1 MiB PreTrainedModel.to:3679 <- <module>:72 <- <module>:23`, `PARAMETER; 74% of
  the peak`:
  parameters of deleted models make up most of the peak.

### memsage preflight report

`memsage preflight --torch` on a MemSage development build of 2026-11-25. This is what `preflight`
printed when the program stopped, from the final snapshot on; the workload's own output and the
interim report printed during training are left out.

```text
memsage · torch preflight · snapshot · process-1344816-08b0c91d9d96 · overhead not measured
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH
CUDA allocated bytes grew 170.9 MiB per step over steps 3-7

IMPACT
  growth          170.9 MiB/step    rise in allocated bytes per step, at the optimizer post-hook, steps 3-7, R² 1.00
  not freed       169.0 MiB         777 blocks allocated in step 8, not freed by step 9
  growth share    96%               of the 177.0 MiB growth in step 8 (not freed ÷ growth)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      2,843.3 MiB       tracked peak 971.5 MiB at step 1 in backward; peak categories unavailable (no
                                    recorded peak of step 1); the peak is the highest bytes at an analysed point on this
                                    device; devices are never summed
  cuda:0 outside the step
                  952.0 MiB         tracked requested bytes, not in the step peaks; setup 952.0 MiB (until the first
                                    training signal; includes step 1's forward)
  optimizer       AdamW foreach (inferred)
                                    configuration, not what executed

EVIDENCE  observed
  allocation site step 1 · transformers-rtdetr-lru-cache-retention/workloads/w0_rtdetr.py:89 in <module>, allocated by
                  aten::zeros_like
                  324.5 MiB (partial: partial from arming)
                                    810 blocks, most often 1 KiB (368 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  6 more recorded entries with --verbose; only the top recorded sites are kept

COVERAGE
  GPU peak and allocation sites recorded
  step changes need at least two analyzer snapshots
  allocation sites measured for 1 steps; of the 1 kept in the record: 0 covered, 1 partial from arming, 0 not covered; 1
  shown, 0 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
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
  Potential leak of GPU memory at transformers-bug/transformers/modeling_utils.py:3679 to: CUDA allocated bytes grew 170.9 MiB per step over steps 3-7 (pid 1344816)
  Model bound automatically: RTDetrV2ForObjectDetection and AdamW (custom loop).
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 1 (rank 0): libcublas.so.13 16.3 MiB, libcudnn_graph.so.9 0.0 MiB.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
        libcudnn_graph.so.9 0.0 MiB in 4 allocations (no symbols)
      Checked over 1 step, to process exit (1 min 51 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] Parameters the optimizer never changed
      Every judged parameter changed at its optimizer's steps (3588 parameter(s); 1272 could not be judged; 156 more never had a gradient and were not judged).
      Checked over 1 step, to process exit (1 min 51 s).
      Not checked: parameter updates — some parameters the optimizer holds never had a gradient, so whether they should have changed was not judged.
      Not checked: parameter updates — some parameters had no sampled position with a non-zero gradient large enough not to round away.
      note: held by the optimizer, with no gradient at any step: model.denoising_class_embed.weight, model.enc_output.0.weight, model.enc_output.0.bias and 153 more.
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 1 step, to process exit (1 min 51 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (1 in all, 0.10 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
capture: 1 + 0 processes, 1621.2 MiB peak (root), complete
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `preflight: POTENTIAL LEAK` and `Potential leak of GPU memory at
  transformers-bug/transformers/modeling_utils.py:3679 to: CUDA allocated bytes grew 170.9 MiB per
  step over steps 3-7`.
- `not freed 169.0 MiB 777 blocks allocated in step 8, not freed by step 9`: one model's parameters
  and buffers per step.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.12.8, PyTorch 2.11.0+cu130, NVIDIA RTX PRO 4500 Blackwell. MemSage's console output as printed; the workload's own lines are cut (`[...]`).

```text
[...]
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH
CUDA allocated bytes grew 172.0 MiB per step over steps 3-7

IMPACT
  growth          172.0 MiB/step    rise in allocated bytes per step, at the optimizer post-hook, steps 3-7, R² 1.00
  not freed       169.0 MiB         777 blocks allocated in step 8, not freed by step 9
  growth share    99%               of the 171.4 MiB growth in step 8 (not freed ÷ growth)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      2,796.5 MiB       tracked peak 924.8 MiB at step 1 in backward; peak categories unavailable (no
                                    recorded peak of step 1); the peak is the highest bytes at an analysed point on this
                                    device; devices are never summed
  cuda:0 outside the step
                  929.2 MiB         tracked requested bytes, not in the step peaks; setup 929.2 MiB (until the first
                                    training signal; includes step 1's forward)
  optimizer       AdamW path unknown
                                    configuration, not what executed

POTENTIAL LEAK
  Potential leak of GPU memory at bug/transformers/modeling_utils.py:3679 to: CUDA allocated bytes grew 172.0 MiB per
  step over steps 3-7 (pid 972249)

EVIDENCE  observed
  allocation site step 1 · transformers-rtdetr-lru-cache-retention/workloads/w0_rtdetr.py:89 in <module>, allocated by
                  aten::zeros_like
                  324.5 MiB (partial: partial from arming)
                                    810 blocks, most often 1 KiB (368 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  6 more recorded entries with --verbose; only the top recorded sites are kept

NEXT
  → HTML report
    memsage report <capture> --html report.html
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch leak/torchmetrics-autograd-graph-retention/paced.py <same arguments>
GPU training evidence and analysis: <capture>/training
```

### How MemSage points to the problem

The reports show that, step after step, an amount equal to a whole model's weights survives, and that
it was allocated where the model is moved to the GPU. A user who deletes the model each step sees that
the deleted models are still alive, so something still references them. Searching RT-DETR v2's
modeling code for what could keep `self` beyond its lifetime finds the cached methods: an `lru_cache`
keyed on `self`. Clearing that cache, or upgrading to a transformers release with PR #45922, releases
the models.

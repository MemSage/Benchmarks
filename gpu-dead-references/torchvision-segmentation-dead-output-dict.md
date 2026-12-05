# TorchVision: segmentation `train_one_epoch` keeps the dead output dict through backward

[← gpu-dead-references](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU memory held by dead references |
| Application | TorchVision v0.29.1 (`1f1a920d`), `references/segmentation/train.py` |
| Upstream report | None. Code: [pytorch/vision `references/segmentation/train.py`, `train_one_epoch`](https://github.com/pytorch/vision/blob/v0.29.1/references/segmentation/train.py) (v0.29.1) |
| Fix / control | No upstream fix. The control is the one-line workaround `del output` after the loss |
| MemSage status | Reported |

### Summary

TorchVision's segmentation reference loop keeps the model's output dict (`out` and, with `--aux-loss`,
`aux`, both upsampled to the full 480 x 480 crop) in a local after the loss. Both tensors stay alive
through backward, the optimizer step and the next forward. With `fcn_resnet101` and batch 4 the peak is
7,475.3 MiB against 7,331.7 MiB with `del output`; the dead dict is 147.7 MiB. The memory is bounded
(one batch's output), not growing.

### Root cause

```python
output = model(image)
loss = criterion(output, target)
optimizer.zero_grad()
...
loss.backward()
optimizer.step()
```

Autograd does not need `out` or `aux`: upsampling saves only sizes, and `cross_entropy` saves its own
`log_softmax` output. The local `output` is their only owner until the next assignment replaces it.

### Reproduction

- The reference's own `train_one_epoch` and `criterion`, with its `utils`, run on the model, optimizer
  and scheduler built as `main()` builds them: `fcn_resnet101` with `aux_loss=True`, 21 classes, random
  weights; SGD (lr 0.01, momentum 0.9, weight decay 1e-4, aux head at 10x lr); `PolynomialLR`; AMP off.
- Bug: `train_one_epoch` as published. Control: `del output` added after the loss line.
- Deviations: synthetic data (8 batches of 4 random 3 x 480 x 480 images, random targets with the top 8
  rows set to ignore) instead of VOC/COCO; a plain list instead of the `DataLoader`; batch 4 instead of
  8; one GPU, no DDP; one epoch of 8 steps.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, torchvision
  0.29.1+cu130, Triton 3.8.0, CPython 3.12.15.

### Measured impact

Measured without MemSage; identical in every launch (3 per variant).

| | Bug | Control (`del output`) |
|---|---|---|
| Peak allocated | 7,838,453,760 B (7,475.3 MiB) | 7,687,852,032 B (7,331.7 MiB) |
| Peak reserved | 8,342 MiB | 7,936 MiB |
| Allocated after step 8 | 835,412,480 B | 682,680,832 B |

The dead dict is 154,828,800 B (147.7 MiB; 2 x 4 x 21 x 480 x 480 x fp32). The allocated peaks differ
by 150,601,728 B (143.6 MiB); the requested-bytes peaks in MemSage's reports differ by exactly
154,828,800 B. The few MiB between the two were not traced (allocator block layout).

### Limitations

- One model, one batch size, synthetic data, one host, one torch version. Batch 8 (the reference
  default) would double the dead dict.
- No upstream report or fix; the control is a workaround.
- The saving is small next to ResNet-101's activations: 1.9% of the peak at batch 4.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` names the dead `output[out]` and `output[aux]` (73.8 MiB
each, 147.7 MiB) at `train.py:120` in `train_one_epoch`, held through backward of step 2 at the step's
peak, with the fix `del`. `memsage run --torch` measures the peak exactly (7,475.3 MiB, in backward); by
design it does not judge whether a reference is dead, and nothing in its report names the dict.

### How it was run

`memsage run --torch` and `memsage preflight --torch` (default window, 5 steps) on the bug, one launch
each, 2026-11-22, through the case's runtime.

| | |
|---|---|
| MemSage build | a MemSage development build |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0; torchvision 0.29.1+cu130 and its v0.29.1 references |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### memsage run report

`memsage run --torch` on the bug, 2026-11-22. The full rendered report; the
reference script's own log lines printed before it are left out.

```text
memsage · torch · overhead not measured   collector 13.2 ms CPU/s, peak RSS 53.9 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (no target process sample)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       2,114.8 MiB       highest resident memory of the training process
  /dev/shm        0.0078 MiB        1 files this job maps or holds; mount 0% of 31,175.4 MiB used

GPU MEMORY
  GPU peak        7,475.3 MiB       highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  allocator peak  7,475.3 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   8,342.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  7,470.3 MiB       tracked requested bytes; step 2 in backward; steady 7,470.3 MiB in backward (steps
                                    2-3), 0 MiB; startup 7,263.1 MiB in backward; usage layer unavailable (baseline not
                                    yet active)
    ACTIVATION    6,335.6 MiB       85% of the peak
    TEMPORARY     460.4 MiB         6% of the peak
    OPTIMIZER_STATE
                  207.2 MiB         3% of the peak
    PARAMETER     207.2 MiB         3% of the peak
    INTERMEDIATE  196.9 MiB         3% of the peak
    call site     1,912.7 MiB       batch_norm:2904 (torch) <- Bottleneck.forward:155 <-
                                    IntermediateLayerGetter.forward:69 <- _Simp; ACTIVATION; 26% of the peak; from B's
                                    peak, built from step 2
    call site     1,912.5 MiB       Conv2d._conv_forward:560 (torch) <- Bottleneck.forward:154 <-
                                    IntermediateLayerGetter.forward:69; ACTIVATION; 26% of the peak
    call site     608.9 MiB         ConvolutionBackward0 ← Conv2d._conv_forward:560 (torch) <-
                                    _SimpleSegmentationModel.forward:27 <; TEMPORARY 460.4 MiB + INTERMEDIATE 112.5 MiB;
                                    8% of the peak
    call site     499.3 MiB         batch_norm:2904 (torch) <- Bottleneck.forward:147 <-
                                    IntermediateLayerGetter.forward:69 <- _Simp; ACTIVATION; 7% of the peak
    call site     499.2 MiB         Conv2d._conv_forward:560 (torch) <- Bottleneck.forward:146 <-
                                    IntermediateLayerGetter.forward:69; ACTIVATION; 7% of the peak
    other sites   2,037.6 MiB       27% of the peak
  cuda:0 allocator at peak
                  8,342.0 MiB       reserved; read at the boundary after step 2; allocated 796.9 MiB, active 796.9 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 7,545.1 MiB:
                                    1,443.1 MiB in split blocks, 6,102.0 MiB other; outside the allocator unavailable
                                    (no target process sample)
  cuda:0 outside the allocator
                  unavailable (no target process sample)
                                    outside the allocator: not judged (no target process sample)
  cuda:0 outside the step
                  6,845.5 MiB       tracked requested bytes, not in the step peaks; setup 6,845.5 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 7,263.1 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 3,019 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 63.3%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch workload.py <same arguments>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  NO LEAK DETECTED                                                  ║
║     Evidence: no growing site in 1 growth window                   ║
╚════════════════════════════════════════════════════════════════════╝
Status: NO LEAK DETECTED
```

Key lines:

- `GPU peak 7,475.3 MiB ... during recorded step 2`, `step 2 in backward`.
- The named call sites are ResNet-101's batch-norm and convolution activations and a convolution
  backward temporary; the 147.7 MiB dict is not among them and has no site or finding of its own.
- `NO SUSTAINED GROWTH`, no finding.

### memsage preflight report

`memsage preflight --torch` on the bug, 2026-11-22. The full rendered output; the
reference script's own warnings and log lines are cut (`[...]`).

```text
preflight: recording until the target exits, 5 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
MemSage WARNING: Correcting symbol for malloc from 0x421760 to 0x79449e6ad730
MemSage WARNING: Correcting symbol for free from 0x421c00 to 0x79449e6ade10
[...]
GPU preflight process-1726410-9e1d0a5f4d9c: measured 
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3 shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
    note: coverage assumes memsage's allocator-history settings stayed in place between boundaries
    note: another thread allocating during a snapshot can move a block to the next step
    Step 1 (allocated since the recording started before the first optimizer step, still live at the step-1 optimizer post-hook, process-wide; partial from arming): 567.0 MiB in 651 blocks
      212.2 MiB  326 blocks, most often 1 KiB (102 of them)  source/vision/train.py:121 in train_one_epoch
      73.8 MiB  1 × 73.8 MiB  torchvision/models/segmentation/_utils.py:28 in forward
      73.8 MiB  1 × 73.8 MiB  torchvision/models/segmentation/_utils.py:34 in forward
      4 B  1 × 4 B  source/vision/train.py:64 in criterion
      207.2 MiB  322 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 2 (allocated since the step-1 post-hook, still live at the step-2 optimizer post-hook, process-wide; covered): 372.4 MiB in 327 blocks
      73.8 MiB  1 × 73.8 MiB  torchvision/models/segmentation/_utils.py:28 in forward
      73.8 MiB  1 × 73.8 MiB  torchvision/models/segmentation/_utils.py:34 in forward
      17.6 MiB  2 blocks, most often 10.5 MiB (1 of them)  source/vision/train.py:109 in train_one_epoch
      4 B  1 × 4 B  source/vision/train.py:64 in criterion
      207.2 MiB  322 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 3 (allocated since the step-2 post-hook, still live at the step-3 optimizer post-hook, process-wide; covered): 372.4 MiB in 327 blocks
      73.8 MiB  1 × 73.8 MiB  torchvision/models/segmentation/_utils.py:28 in forward
      73.8 MiB  1 × 73.8 MiB  torchvision/models/segmentation/_utils.py:34 in forward
      17.6 MiB  2 blocks, most often 10.5 MiB (1 of them)  source/vision/train.py:109 in train_one_epoch
      4 B  1 × 4 B  source/vision/train.py:64 in criterion
      207.2 MiB  322 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Allocation sites, not holders: where the bytes were allocated, not what keeps them alive.
  GPU 0: peak 7,838,398,288 B; final 825,461,324 B
  4 more step comparisons in analysis.json (analysis.increments)
  Process native aggregate (all devices, not per device): CUDA allocations=9,648, frees=8,359, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: not_collected
    Full inventory: <capture>/training/process-1726410-9e1d0a5f4d9c/live-storage.json
  Limitation: Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
  Details: <capture>/training/process-1726410-9e1d0a5f4d9c/analysis.json
  (reported while the target was still training; the final report is written when it exits)
memsage · torch preflight · snapshot · process-1726410-9e1d0a5f4d9c · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      7,475.3 MiB       tracked peak 7,475.3 MiB at step 2 in backward; by category below, from B's peak,
                                    built from step 2; the peak is the highest bytes at an analysed point on this
                                    device; devices are never summed
    ACTIVATION    6,335.6 MiB       85% of the tracked peak
    TEMPORARY     460.4 MiB         6% of the tracked peak
    OPTIMIZER_STATE
                  207.2 MiB         3% of the tracked peak
    PARAMETER     207.2 MiB         3% of the tracked peak
    INTERMEDIATE  201.9 MiB         3% of the tracked peak
    call site     1,912.7 MiB       batch_norm:2904 (torch) <- Bottleneck.forward:155 <-
                                    IntermediateLayerGetter.forward:69 <- _Simp; ACTIVATION; 26% of the tracked peak;
                                    from B's peak, built from step 2
    call site     1,912.5 MiB       Conv2d._conv_forward:560 (torch) <- Bottleneck.forward:154 <-
                                    IntermediateLayerGetter.forward:69; ACTIVATION; 26% of the tracked peak
    call site     608.9 MiB         ConvolutionBackward0 ← Conv2d._conv_forward:560 (torch) <-
                                    _SimpleSegmentationModel.forward:27 <; TEMPORARY 460.4 MiB + INTERMEDIATE 112.5 MiB;
                                    8% of the tracked peak
    call site     499.3 MiB         batch_norm:2904 (torch) <- Bottleneck.forward:147 <-
                                    IntermediateLayerGetter.forward:69 <- _Simp; ACTIVATION; 7% of the tracked peak
    call site     499.2 MiB         Conv2d._conv_forward:560 (torch) <- Bottleneck.forward:146 <-
                                    IntermediateLayerGetter.forward:69; ACTIVATION; 7% of the tracked peak
    other sites   2,042.6 MiB       27% of the tracked peak
  cuda:0 outside the step
                  6,845.5 MiB       tracked requested bytes, not in the step peaks; setup 6,845.5 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 7,263.1 MiB, is not setup's)

EVIDENCE  observed
  allocation site step 1 · source/vision/train.py:121 in train_one_epoch
                  212.2 MiB (partial: partial from arming)
                                    326 blocks, most often 1 KiB (102 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  11 more recorded entries with --verbose

COVERAGE
  allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3
  shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch workload.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>/training
preflight: WARN
  Model bound automatically: FCN and SGD (custom loop).
  [warn] GPU memory held only by dead Python references
      147.7 MiB is held only by locals the code does not read again, held through backward of step 2 (this call's peak 7,475.3 MiB, the step's peak):
  output[aux] (73.8 MiB)  train.py:120 in train_one_epoch, held until the function returns
  output[out] (73.8 MiB)  train.py:120 in train_one_epoch, held until the function returns
      Checked over 5 steps (12.3 s).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [skip] GPU memory outside the PyTorch allocator
      GPU memory outside the PyTorch allocator could not be judged.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry; survival not judged: the ledger could not hook a family of driver calls, so it was not judged; NCCL was in use before MemSage activated, so a communicator initialization's outcome (live, or pending until its NCCL group ends) may be misread; this MemSage build does not track NCCL communicators' lifetimes, so communicator survival was not judged; a library loaded since the last check had not yet had its routes to ncclCommDestroy or ncclCommAbort checked, so communicator survival was not judged at that step), PyTorch other 0.0 MiB, libcudnn_graph.so.9 0.0 MiB.
      Checked over 5 steps (12.3 s).
      Not checked: GPU memory outside the PyTorch allocator — the ledger could not hook a family of driver calls, so it was not judged.
      Not checked: GPU memory outside the PyTorch allocator — NCCL was in use before MemSage activated, so a communicator initialization's outcome (live, or pending until its NCCL group ends) may be misread.
      Not checked: GPU memory outside the PyTorch allocator — this MemSage build does not track NCCL communicators' lifetimes, so communicator survival was not judged.
      Not checked: GPU memory outside the PyTorch allocator — a library loaded since the last check had not yet had its routes to ncclCommDestroy or ncclCommAbort checked, so communicator survival was not judged at that step.
      note: Each rank's evidence is in --json.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (12.3 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 1.56 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
capture: 1 + 0 processes, 1091.3 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `[warn] GPU memory held only by dead Python references`: `147.7 MiB ... held through backward of
  step 2 (this call's peak 7,475.3 MiB, the step's peak)`.
- `output[aux] (73.8 MiB)` and `output[out] (73.8 MiB)`, both `train.py:120 in train_one_epoch`: the
  two entries of the dict held by `output`.
- ``-> Delete the name after its last use (`del name`)``: the fix.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.12.15, PyTorch 2.14.1+cu130, NVIDIA RTX PRO 4500 Blackwell. MemSage's console output as printed; the workload's own lines are cut (`[...]`). New since the run above: the warning "GPU memory held across a peak after its last use", which points at the same tensor as the dead-reference warning.

```text
[...]
preflight: WARN
  Model bound automatically: FCN and SGD (custom loop).
  [warn] GPU memory held only by dead Python references
      147.7 MiB is held only by locals the code does not read again, held through backward of step 2 (this call's peak 7,475.3 MiB, the step's peak):
  output[aux] (73.8 MiB)  train.py:120 in train_one_epoch, held until the function returns
    last read or written by cross_entropy_loss outside forward, backward and the optimizer step of step 2
  output[out] (73.8 MiB)  train.py:120 in train_one_epoch, held until the function returns
    last read or written by cross_entropy_loss outside forward, backward and the optimizer step of step 2
  147.7 MiB of it idle across the step's peak; not saved for backward
      Checked over 5 steps (8.1 s).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [warn] GPU memory held across a peak after its last use
      147.7 MiB of GPU memory stayed allocated across the peak of step 2 (7,475.3 MiB) after its last observed use:
  73.8 MiB, last used by aten::cross_entropy_loss outside forward, backward and the optimizer step of step 2; its release was requested outside forward, backward and the optimizer step of step 3; held only by output[out], train.py:120 in train_one_epoch (dead references, B14); not saved for backward; allocated at _utils.py:28 in forward (aten::upsample_bilinear2d) (3 times)
  73.8 MiB, last used by aten::cross_entropy_loss outside forward, backward and the optimizer step of step 2; its release was requested outside forward, backward and the optimizer step of step 3; held only by output[aux], train.py:120 in train_one_epoch (dead references, B14); not saved for backward; allocated at _utils.py:34 in forward (aten::upsample_bilinear2d) (3 times)
      Checked over 5 steps (8.1 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier.
  Delayed free at train.py:111 (train_one_epoch): `output` holds 147.7 MiB in 2 Tensors on cuda:0, 2% of the 7.3 GiB
  peak of tracked CUDA bytes on cuda:0; train_one_epoch does not read it again but keeps it until line 111 reassigns it
  (pid 944731)
  [pass] GPU memory outside the PyTorch allocator
      No growth in GPU memory the ledger observed outside the PyTorch allocator (families: context, host, linear; 1 device(s) over 1 rank(s); IPC imports and VMM imports not judged: no such call observed), as of step 5.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcudnn_graph.so.9 0.0 MiB.
      Where it was allocated:
        libcudnn_graph.so.9 0.0 MiB in 4 allocations (no symbols)
      Checked over 5 steps (8.1 s).
      note: IPC imports were not judged: no IPC call was observed in a process with a step window (workers that never bind, such as torch.multiprocessing children, are not observed).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (8.1 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.51 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
```

### How MemSage points to the problem

The `preflight` warning names the two entries of the dict, `output[out]` and `output[aux]` (73.8 MiB
each), at `train.py:120` in `train_one_epoch`, held through backward at the step's peak. That points the
user to the `output` local, which is not read after the loss, and the warning's remedy, `del output`
after the loss, is the fix. Run mode alone would not lead there: the 147.7 MiB hides among ResNet-101's
activations (1.9% of the peak).

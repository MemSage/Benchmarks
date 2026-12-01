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
peak, with the fix `del`. On the `del output` control it makes no claim. `memsage run --torch` measures
the bug's peak exactly (7,475.3 MiB, in backward); by design it does not judge whether a reference is
dead, and run mode shows the dead dict only as a difference against the control.

### How it was run

`memsage preflight --torch` and `memsage run --torch`, 2026-11-22, one launch per variant and mode,
except: the `run` control lost its capture (an intermittent MemSage issue) and was not rerun, and the
`preflight` control was rerun until its dead-reference check ran (36 inspections). Earlier `run --torch`
verifications: 2026-11-11 (3 per variant) and 2026-11-14 (bug, 1).

| | |
|---|---|
| MemSage build | `504d6cfb` (1.0.0, a MemSage development build); the rerun `preflight` control on `dccc8993`; `3ec0e62e` on 2026-11-11; `11ecb644a` on 2026-11-14 |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0; torchvision 0.29.1+cu130 and its v0.29.1 references |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### What MemSage reported on the bug

`preflight --torch` (dead-reference check, B14):

| | |
|---|---|
| Names | `output[out]` and `output[aux]` (container paths through the dict held by `output`) |
| Size | 73.8 MiB each, 147.7 MiB in all |
| Site | `train.py:120` in `train_one_epoch` |
| Held | through backward of step 2, at the step's peak |
| Fix | `del` |

`run --torch` (2026-11-22): exact GPU peak 7,475.3 MiB in backward; `NO SUSTAINED GROWTH`, no finding.
In the 2026-11-11 reports, the bug's tracked peak (7,833,155,408 B), ACTIVATION and "other sites" were
each exactly 154,828,800 B higher than the control's; the five largest call sites (ResNet `Bottleneck`
batch norm and convolution activations, a `ConvolutionBackward0` temporary) were identical.

### How MemSage points to the problem

The `preflight` warning names the two entries of the dict, `output[out]` and `output[aux]` (73.8 MiB
each), at `train.py:120` in `train_one_epoch`, held through backward at the step's peak. That points the
user to the `output` local, which is not read after the loss, and the warning's remedy, `del output`
after the loss, is the fix. Run mode alone would not lead there: the 147.7 MiB hides among ResNet-101's
activations.

### Control

- `preflight --torch`: the dead-reference check ran (36 inspections) and made no claim.
- `run --torch`: no 2026-11-22 MemSage peak (lost capture, not rerun); the workload's own measurement of
  the same launch is 7,331.7 MiB. On 2026-11-11, `run --torch` measured the control's peak exactly, in
  step 2's backward, in 3 of 3 launches.

### What the report does and does not say

- `preflight` names both dict entries, their size, the line and the remedy, at a size just above the
  check's warning floor (the dict is 1.9% of the peak).
- In `run` mode the 147.7 MiB is visible only by comparing with the control; no call site, holder or
  finding names it.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-11 | `3ec0e62e` | bug and control without MemSage, 3 each | 6/6 reproduced, identical bytes |
| 2026-11-11 | `3ec0e62e` | `run --torch`, 3 per variant | exact peak in backward 3/3 each, all 8 steps captured |
| 2026-11-14 | `11ecb644a` | `run --torch`, bug x1 | exact peak, step 2, backward |
| 2026-11-22 | `504d6cfb` | `run --torch`, 1 per variant | bug: exact peak 7,475.3 MiB; control: capture lost, not rerun |
| 2026-11-22 | `504d6cfb` / `dccc8993` | `preflight --torch`, bug x1, control rerun until the check ran | bug: `output[out]` and `output[aux]` named; control: no finding |

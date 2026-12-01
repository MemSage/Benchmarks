# Transformers: `device_map={"": 0}` in a two-rank job puts rank 1 on GPU 0

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | transformers 5.8.0 `from_pretrained` with torch 2.11.0 (`torch.distributed`, 2 ranks); TRL not involved |
| Upstream report | [huggingface/trl#4419](https://github.com/huggingface/trl/issues/4419) (closed 2026-06-10 as a sizing question, no fix). This is a constructed case for the mechanism behind it, not a reproduction of that report |
| Fix / control | Control: no `device_map`; each rank moves its model to its own device (`cuda:<local_rank>` if it exists, else the CPU) |
| MemSage status | Reported |

### Summary

A multi-process job intends one device per rank. A model loaded with `device_map={"": 0}`, which is
right in a single-GPU script, places the model on GPU 0 in every process. Nothing raises: each rank
trains, gradients are averaged and losses are finite, but GPU 0 holds the memory of every rank. In
the two-rank reproduction, rank 1's parameters are on `cuda:0` and rank 1 holds a CUDA context with
594.0 MiB (622,854,144 B) of PyTorch reserved memory on GPU 0, next to rank 0's 594.0 MiB (3/3 runs).

### Root cause

`device_map={"": 0}` maps the whole model to device 0 regardless of the process's rank:

```python
# bug: copied from a single-GPU script, on every rank
model = AutoModelForCausalLM.from_pretrained(model_dir, device_map={"": 0})
# control: no device_map, each rank on its own device
model = AutoModelForCausalLM.from_pretrained(model_dir).to(device)
```

transformers 5.8.0 does not record `hf_device_map` for a one-device map, so it is `None` in both
arms and does not reveal the placement.

### Reproduction

- Two ranks under `torch.distributed.run`, data parallelism by hand over gloo, a tiny randomly
  initialized Llama (vocabulary 8192, hidden 512, 6 layers), 5 AdamW steps, batch 4 x 128 tokens.
- One GPU host, so the job's rule is "rank r on `cuda:r` if it exists, else the CPU": in the control
  rank 0 is on `cuda:0` and rank 1 on the CPU.
- Deviations from the report: one GPU instead of eight; gloo instead of DeepSpeed ZeRO-3;
  `device_map={"": 0}` instead of `device_map="auto"` (on one GPU both place the whole model on
  GPU 0; `"auto"` was not run).
- Environment: NVIDIA RTX PRO 4500 Blackwell (32 GB), CPython 3.12.15, torch 2.11.0+cu130,
  transformers 5.8.0, accelerate 1.13.0, safetensors 0.8.0.

### Measured impact

Without MemSage, 3 runs per arm:

| | Bug (`device_map={"": 0}`) | Control (own device per rank) |
|---|---|---|
| rank 0 | `cuda:0`, 594.0 MiB reserved | `cuda:0`, 594.0 MiB reserved |
| rank 1 | `cuda:0`, CUDA context and 594.0 MiB reserved on GPU 0 | CPU, CUDA not initialized |
| losses | 5 finite per rank | 5 finite per rank |

### Limitations

- Constructed case: it does not reproduce trl#4419's out-of-memory, and DeepSpeed, FSDP, DDP,
  `accelerate launch`, several GPUs or several hosts were not tested.
- The control's CPU rank is the only two-rank placement on one GPU in which ranks do not share it.
- The control holds only with torch 2.11.0: from torch 2.13.0, `AdamW.step` initializes CUDA in the
  CPU rank (observed with torch 2.14.1), so rank 1 then holds a context on GPU 0 without MemSage.
- The model is tiny; nothing runs out of memory.

## Part 2: MemSage report

### Verdict

**Reported.** Under `memsage preflight --torch`, the GPU-sharing check (B12, `gpu_sharing`) warns
with coverage measured in 3 of 3 bug runs that one GPU is used by 2 ranks on one host, with rank 0
and rank 1 each holding 594.0 MiB on it. In 3 of 3 control runs B12 passes with coverage measured.
An unrelated check (`cycle_held_memory`) warned in 3 of the 6 monitored runs (1 bug, 2 control).

### How it was run

`memsage preflight --torch --steps 6` around `python -m torch.distributed.run --nproc-per-node=2`
with the 5-step workload, which binds model and optimizer on each rank; then `memsage report --json`.
2026-11-13. B12 lists, per rank, the GPUs it holds a primary CUDA context on (PCI address, PyTorch
reserved bytes) at bind and at every step boundary.

| | |
|---|---|
| MemSage | 1.0.0, MemSage build `a5e580af6` |
| Python | CPython 3.12.15 |
| PyTorch | 2.11.0+cu130 |
| Libraries | transformers 5.8.0, accelerate 1.13.0, safetensors 0.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB (one GPU) |

### What MemSage reported on the bug

B12, 3 of 3 bug runs, coverage `measured` (5 step samples per rank); the GPU identifier is
shortened here:

```text
GPU cuda:0 (GPU-…) is used by 2 ranks on one host: rank 0 holds 594.0 MiB, and rank 1 holds 594.0 MiB on it too (PyTorch reserved memory, the largest at a sample).
```

### How MemSage points to the problem

The user sees that rank 1, which should have its own device, holds 594.0 MiB on the same physical
GPU as rank 0. That points to where rank 1's model and CUDA context were placed, and checking the
model loading on each rank shows `device_map={"": 0}` sending every rank to GPU 0. Loading without
that map and moving each rank's model to its own device removes the sharing, and B12 then passes.

### Control

B12 passes with coverage measured in 3 of 3 runs:

```text
Each rank keeps its GPU memory on GPUs no other rank uses (2 ranks, 1 GPU(s)), in the measured steps.
```

No false positive. `cycle_held_memory` warned in control runs 1 and 2 (1.0 to 3.0 MiB freed by a
garbage collection on rank 0, also in bug run 3); it is not about this mechanism. Control run 3's
report verdict was `inconclusive` with no check warning.

### What the report does and does not say

- It reports which ranks share which physical GPU and how much each holds. It does not read
  `device_map`, `hf_device_map` or the training engine, so it does not name the loading line.
- B12 reports intentional oversubscription the same way; a control with both ranks on the one GPU
  would warn by design.
- A single rank whose map spans several GPUs while ZeRO or FSDP also places the model is not covered
  by B12 and was not tested.
- With torch 2.13.0 and later the control's CPU rank initializes CUDA itself, and B12 then warns on
  the control, accurately.
- Launching through a `bin/torchrun` shell trampoline (long venv path) made MemSage treat the root
  as a native program and run no checks; the runs used `python -m torch.distributed.run`.

### Verification record

| Arm | Runs | B12 | Other checks |
|---|---|---|---|
| bug, no MemSage | 3 | — | rank 1 on `cuda:0` 3/3 |
| control, no MemSage | 3 | — | rank 1 on CPU 3/3 |
| bug, MemSage | 3 | warn, measured, 3/3 | `cycle_held_memory` warned in run 3 |
| control, MemSage | 3 | pass, measured, 3/3 | `cycle_held_memory` warned in runs 1 and 2 |

Two earlier monitored trial runs gave the same B12 results and are not counted.

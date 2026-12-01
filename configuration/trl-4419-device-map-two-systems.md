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

**Reported.** Under `memsage preflight --torch`, the GPU-sharing check (B12, `gpu_sharing`, "Ranks
sharing one GPU") warns with coverage measured in 3 of 3 bug runs that one GPU is used by 2 ranks on
one host, with rank 0 and rank 1 each holding 594.0 MiB on it.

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

### memsage run report

Not run for this case.

### memsage preflight report

MemSage build `a5e580af6`, 2026-11-13, `memsage preflight --torch --steps 6` around a two-rank
`torch.distributed.run`, bug run 1 of 3. This is the final report the launch printed (its standard
error from the first report header on). The GPU training capture was not built into this runtime,
so each of the three processes (the launcher and two ranks) printed the same `UNAVAILABLE` snapshot;
the second and third are cut at `[...]`. The GPU identifier is shortened. Runs 2 and 3 printed the
same B12 warning with the same figures; in run 3 the unrelated `cycle_held_memory` check also warned.

```text
memsage · torch preflight · snapshot · process-19913-39ea92884031 · overhead not measured
────────────────────────────────────────────────────────────────────────────
UNAVAILABLE  capture unavailable
No GPU training capture (capture_initialization_or_finalization_failed, training_runtime_probe_failed)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  No per-device GPU peak was recorded.

COVERAGE
  live storage cut unavailable: live_storage_missing
  step changes unavailable (unavailable: capture_initialization_or_finalization_failed, training_runtime_probe_failed)

NEXT
  → inspect the capture's detail
    memsage report <output> --verbose
    machine-readable: memsage report <output> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
[...]
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <output>
preflight: WARN
  [skip] Redundant copies under sharding
      Sharding redundancy could not be decided.
      Checked over 5 steps (5 microsteps, 3.9 s).
      Not checked: sharding redundancy — the ranks run a model with no recognised distributed wrapper, so replication cannot be confirmed.
      note: Each rank's evidence is in --json.
  [warn] Ranks sharing one GPU
      GPU cuda:0 (GPU-…) is used by 2 ranks on one host: rank 0 holds 594.0 MiB, and rank 1 holds 594.0 MiB on it too (PyTorch reserved memory, the largest at a sample).
      Checked over 5 steps (5 microsteps, 3.9 s).
      -> Each rank should keep its memory on its own GPU: call torch.cuda.set_device(local_rank) before any CUDA work, and load models with device_map={"": local_rank} or without device_map.
  [skip] Requested optimizations that did not run
      Whether the requested optimization ran is unknown.
      Checked over 5 steps (5 microsteps, 3.9 s).
      Not checked: requested optimizations — the requested attention implementation has no adapter, so which backend ran is unknown.
      note: torch 2.11.0+cu130 was observed, but the check was tested with torch 2.14.
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 5 steps (5 microsteps, 3.9 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (10 in all, 0.41 s per process); those steps ran with this memory freed
preflight advisory reports: <output>
capture: 1 + 2 processes, 4.6 MiB peak (root), complete
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `preflight: WARN` / `[warn] Ranks sharing one GPU`: B12, the only check that warns.
- `GPU cuda:0 (GPU-…) is used by 2 ranks on one host: rank 0 holds 594.0 MiB, and rank 1 holds
  594.0 MiB on it too`: rank 1, which should be elsewhere, has its memory on rank 0's GPU.
- `-> ... load models with device_map={"": local_rank} or without device_map.`: the remedy names
  the setting that causes it.

### How MemSage points to the problem

The user sees that rank 1, which should have its own device, holds 594.0 MiB on the same physical
GPU as rank 0. That points to where rank 1's model and CUDA context were placed, and checking the
model loading on each rank shows `device_map={"": 0}` sending every rank to GPU 0. Loading without
that map and moving each rank's model to its own device removes the sharing.

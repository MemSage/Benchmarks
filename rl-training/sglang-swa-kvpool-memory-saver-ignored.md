# SGLang: the SWA KV pool ignores the memory saver, so a release leaves the KV cache resident

[← rl-training](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | RL training and rollout stacks |
| Application | SGLang 0.5.10 (torch 2.9.1+cu128, torch_memory_saver 0.0.9, flashinfer 0.6.7.post2) |
| Upstream report | [radixark/miles#860](https://github.com/radixark/miles/issues/860), open; fixed in SGLang by [sgl-project/sglang#40979](https://github.com/sgl-project/sglang/pull/40979) (merged 2026-09-29); an earlier fix, [sgl-project/sglang#22807](https://github.com/sgl-project/sglang/pull/22807), was closed unmerged |
| Fix / control | The issue's two-line fix applied to 0.5.10; a second control, `--disable-hybrid-swa-memory`, uses the ordinary MHA pool |
| MemSage status | Reported |

### Summary

With `--enable-memory-saver`, `POST /release_memory_occupation` is how a colocated RL trainer (Miles
with Megatron) gets the GPU back from SGLang before training. For sliding-window (SWA) models, SGLang
0.5.10 frees almost nothing: 0.2% of a 24.20 GiB KV pool in this reproduction. A trainer-sized 12 GiB
allocation made after the release then hits CUDA OOM, which is the trainer OOM in the report. Both
controls free 100.2-100.3% of the same pool and the 12 GiB allocation succeeds.

### Root cause

Two places in SGLang 0.5.10, as the report gives them and confirmed in the installed source:

1. `SWAKVPool.__init__` (`mem_cache/swa_memory_pool.py:59`) overwrites the flag for both sub-pools:
   ```python
   kwargs["enable_memory_saver"] = False
   ```
2. The CUDA construction site (`model_executor/model_runner_kv_cache_mixin.py:632`) never passes
   `server_args.enable_memory_saver` to `SWAKVPool`.

The sub-pools therefore allocate their K/V buffers outside the memory saver's `kv_cache` region, and
`pause("kv_cache")` has nothing to unmap. Other pool classes allocate inside
`memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE)`. The fix uses
`kwargs.setdefault("enable_memory_saver", False)` and passes the server's flag at the CUDA call.
Affected: models 0.5.10 routes to `SWAKVPool` (Llama4, GptOss, MiMoV2, Step3p5); full-attention
models are not.

### Reproduction

- Model: a random-weight `GptOssForCausalLM` with gpt-oss's layout (alternating sliding-window 128 and
  full attention, head_dim 64, 8 KV heads, attention sinks, MoE), scaled down to 8 layers, hidden size
  1024 and 8 experts (584 MB). `--mem-fraction-static 0.8`, TP=1.
- Each arm starts one server, generates, releases and resumes `kv_cache`, releases everything, then a
  separate process allocates 12 GiB (the trainer probe), then resumes and generates again. GPU memory
  is read per process from `nvidia-smi`, summed over the server's process tree.
- Arms: bug (0.5.10), control-fixed (0.5.10 plus the issue's fix), control-noswa
  (`--disable-hybrid-swa-memory`).
- For MemSage, a colocated job: a small trainer starts the arm's server as its child, and twice runs
  generate, release everything, two AdamW steps of a 33.6M-parameter model, and resume.
- Deviations: not gpt-oss-120b, not Megatron (one 12 GiB `torch.empty` stands in for the trainer),
  TP=1 on one GPU instead of the report's TP=4 Ray setup.
- Hardware/runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB, sm_120), driver 595.99.02, CPython 3.12.7.

### Measured impact

Without MemSage, 2026-11-20; GPU memory of the server's process tree in MiB; pool 24.20 GiB in every arm:

| Arm | Pool | Loaded | After `kv_cache` release | After full release | KV freed | 12 GiB probe |
|---|---|---:|---:|---:|---:|---|
| control-noswa | MHATokenToKVPool | 26,076 | 1,224 | 676 | 100.3% | OK |
| control-fixed | SWAKVPool | 26,104 | 1,264 | 716 | 100.2% | OK |
| bug | SWAKVPool | 26,104 | 26,064 | 25,516 | 0.2% | OOM |

The bug's probe error: "Tried to allocate 12.00 GiB. GPU 0 has a total capacity of 31.37 GiB of which
6.18 GiB is free. Process … has 24.92 GiB memory in use". Generation works after every resume in all
arms. Pilot runs gave identical numbers to the MiB.

### Limitations

- A scaled-down random-weight model; the real models' MXFP4 MoE path is not exercised. The pool code is
  the same for any `GptOssForCausalLM`.
- The trainer is a probe, not Megatron's initialization.
- The control is the issue's patch on 0.5.10; the merged upstream fix (#40979, in v0.5.22) was not run.

## Part 2: MemSage report

### Verdict

**Reported.** Run as the colocated RL job it is, with the trainer under `memsage preflight --torch`,
the colocated-engine check (B17, `colocated_engine`) warns that the SGLang engine held 24.9 GiB at
every training step although it can release its memory. On the fixed control the same check passes:
the engine released its memory. The SGLang server run alone under `memsage run --torch` was not
diagnosed (see below).

### How it was run

`memsage preflight --torch --seconds 900` on the trainer, which starts the arm's SGLang server as its
own child; one launch per arm (bug, control-fixed), 2026-11-29. B17 reads each generation engine's
GPU bytes on the device through NVML at every optimizer step.

| | |
|---|---|
| MemSage | 1.0.0, MemSage build `3595f207` (built for torch 2.9.1, with `pynvml`) |
| Python | CPython 3.12.7 |
| PyTorch | 2.9.1+cu128 |
| Libraries | SGLang 0.5.10, torch_memory_saver 0.0.9, transformers 5.3.0, flashinfer 0.6.7.post2, triton 3.5.1 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### What MemSage reported on the bug

| Arm | Server MiB, generating to during training (rounds 1, 2) | B17 | Verdict |
|---|---|---|---|
| bug | 26,104 to 25,502; 26,150 to 25,504 | `warn` | `WARN` |

B17's finding on the bug:

```text
SGLang held 24.9 GiB at 4 of 4 training steps, 25.5 GiB at most; it can release its memory but did not
```

### How MemSage points to the problem

The trainer's preflight report says, in one line, that the SGLang engine sharing the GPU held 24.9 GiB at every training step although it can release its memory, and that it did not. That moves the user's attention from the trainer that ran out of memory to the engine and its `/release_memory_occupation` call: the release was made, but the memory stayed. Comparing the engine's memory before and after a release, and which allocations sit inside the memory saver's region, then leads to the SWA KV pool that is created outside it, which is what the upstream fix changes.

### Control

| Arm | Server MiB, generating to during training (rounds 1, 2) | B17 | Verdict |
|---|---|---|---|
| control-fixed | 26,104 to 702; 26,150 to 704 | `pass`: held 702.0 MiB to 704.0 MiB at 4 of 4 training steps, 25.5 GiB at most; it released its memory | no findings |

The `--disable-hybrid-swa-memory` control was not run under this workload.

### What the report does and does not say

- It says the engine that shares the GPU with training did not release memory it is able to release,
  with the bytes held at each step. It does not name the KV pool, `SWAKVPool`, or the dropped
  `enable_memory_saver` flag.
- It needs the colocated job: with a single generation before the first step, B17 never sees the engine
  at full size and the control is `skip` ("whether it released its memory is unknown"); hence two
  rounds.
- The server alone, under `memsage run --torch` (MemSage 1.0.0, build `d5dbd788`, 2026-11-20), is
  not diagnosed: the report is `NOT EVALUATED — CUDA growth not evaluated: no optimizer step, step
  marker or backward pass was seen`, with an allocator peak of 0 MiB and no pool site in either arm.
  Its leak status was `NO LEAK DETECTED` for the bug and `LEAK CHECK INCONCLUSIVE` for the control;
  memory that stays resident after a release is not growth, so that status says nothing about this bug.
  That run was not repeated on the newer build.

### Verification record

| Date | Mode | Arm | Launches | Outcome |
|---|---|---|---|---|
| 2026-11-29 | `memsage preflight --torch`, colocated job | bug | 1 | B17 `warn`, `WARN` |
| 2026-11-29 | `memsage preflight --torch`, colocated job | control-fixed | 1 | B17 `pass`, no findings |
| 2026-11-20 | `memsage run --torch`, server alone | bug, control-fixed | 1 each | `NOT EVALUATED`, no site named |

Each preflight launch took about a minute. Other models and repeats were not run.

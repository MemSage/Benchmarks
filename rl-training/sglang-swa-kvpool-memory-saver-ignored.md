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
every training step although it can release its memory. The SGLang server run alone under
`memsage run --torch` was not diagnosed: CUDA was not evaluated and no pool site was named.

### How it was run

- `memsage preflight --torch --seconds 900` on the trainer, which starts the bug arm's SGLang server as
  its own child and twice runs generate, release everything, two AdamW steps, and resume; one launch,
  2026-11-29, MemSage build `3595f207` (built for torch 2.9.1, with `pynvml`). B17 reads each
  generation engine's GPU bytes on the device through NVML at every optimizer step. The server's memory
  went from 26,104 MiB generating to 25,502 MiB during training in round 1, and from 26,150 to
  25,504 MiB in round 2.
- `memsage run --torch --no-live -m sglang.launch_server …` on the server alone (generate, release,
  12 GiB trainer probe, resume), 2026-11-20, MemSage 1.0.0 build `d5dbd788` (deep build against
  CUDA 13.0).

| | |
|---|---|
| MemSage | 1.0.0, MemSage build `3595f207` (`preflight`); build `d5dbd788` (`run`) |
| Python | CPython 3.12.7 |
| PyTorch | 2.9.1+cu128 |
| Libraries | SGLang 0.5.10, torch_memory_saver 0.0.9, transformers 5.3.0, flashinfer 0.6.7.post2, triton 3.5.1 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

MemSage build `d5dbd788`, 2026-11-20, `memsage run --torch --no-live` on the bug arm's SGLang server
alone. The full rendered report:

```text
memsage · torch · overhead not measured   collector 42.1 ms CPU/s, peak RSS 72.9 MiB
────────────────────────────────────────────────────────────────────────────
NOT EVALUATED
CUDA growth not evaluated: no optimizer step, step marker or backward pass was seen

CPU MEMORY
  host peak       1,243.1 MiB       highest resident memory of the training process

GPU MEMORY
  allocator peak  0 MiB             the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   0 MiB             allocator-reserved bytes, whole run; not added to allocated

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  NO LEAK DETECTED                                                  ║
║     Evidence: no growing site in 2 growth windows                  ║
╚════════════════════════════════════════════════════════════════════╝
  Scope         : windows record joined processes; 24 forked processes not
                  checked
Status: NO LEAK DETECTED
```

Key lines:

- `NOT EVALUATED` / "CUDA growth not evaluated: no optimizer step, step marker or backward pass was
  seen": a server has no training step, so `run` does not judge its GPU memory.
- `allocator peak 0 MiB`: the KV pool is not seen through the PyTorch allocator, and no pool site is
  named.
- `NO LEAK DETECTED`: memory that stays resident after a release is not growth, so this status says
  nothing about the bug. This mode does not identify it.

### memsage preflight report

MemSage build `3595f207`, 2026-11-29, `memsage preflight --torch --seconds 900` on the colocated job's
trainer (bug arm). The full rendered report:

```text
preflight: WARN
  Model bound automatically: Sequential and AdamW (custom loop).
  [warn] Generation engine awake during training
      On rank 0's GPU, SGLang (process 687035) held 24.9 GiB at 4 of 4 training steps, 25.5 GiB at most; it can release its memory but did not.
      Checked over 4 steps, to process exit (12.6 s).
      -> Release the engine's memory after each generation and check that it falls (vLLM: sleep / wake_up; SGLang: release_memory_occupation / resume_memory_occupation), or give the engine a smaller share.
  [pass] GPU memory outside the PyTorch allocator
      No growth in GPU memory the ledger observed outside the PyTorch allocator (families: context, linear; 1 device(s) over 1 rank(s); IPC imports and VMM imports not judged: no such call observed), as of step 4.
      Outside the allocator at step 4, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcublas.so.12 16.3 MiB.
      Where it was allocated:
        libcublas.so.12 16.3 MiB in 6 allocations (no symbols)
      Checked over 4 steps, to process exit (12.6 s).
      note: IPC imports were not judged: no IPC call was observed in a process with a step window (workers that never bind, such as torch.multiprocessing children, are not observed).
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 4 steps, to process exit (12.6 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (4 in all, 0.24 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Requested optimizations that did not run

memsage · torch preflight · snapshot · process-686852-f13a6dfa7285 · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

IMPACT
  GPU growth      not judged        4 steps watched (too few steps)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      659.9 MiB         tracked peak 659.9 MiB at step 1 in optimizer; this run's optimizer: AdamW foreach
                                    (inferred); fused=True is an option to compare; by category below, from step 1's
                                    startup peak; the peak is the highest bytes at an analysed point on this device;
                                    devices are never summed
    OPTIMIZER_STATE
                  256.1 MiB         39% of the tracked peak
    AUTOGRAD      136.2 MiB         21% of the tracked peak
    PARAMETER     128.1 MiB         19% of the tracked peak
    TEMPORARY     128.1 MiB         19% of the tracked peak
    ACTIVATION    9.1 MiB           1% of the tracked peak
    call site     136.2 MiB         AddmmBackward0 ← Linear.forward:134 (torch) <- main:119 <- <module>:145; AUTOGRAD;
                                    21% of the tracked peak; from step 1's startup peak
    call site     128.1 MiB         Adam._init_group:177 (torch) <- main:120 <- <module>:145; OPTIMIZER_STATE; 19% of
                                    the tracked peak
    call site     128.1 MiB         Adam._init_group:181 (torch) <- main:120 <- <module>:145; OPTIMIZER_STATE; 19% of
                                    the tracked peak
    call site     128.1 MiB         main:103 <- <module>:145; PARAMETER; 19% of the tracked peak
    call site     128.1 MiB         _multi_tensor_adam:777 (torch) <- main:120 <- <module>:145; TEMPORARY; 19% of the
                                    tracked peak
    call site     9.1 MiB           Linear.forward:134 (torch) <- main:119 <- <module>:145; ACTIVATION; 1% of the
                                    tracked peak
  cuda:0 outside the step
                  157.2 MiB         tracked requested bytes, not in the step peaks; setup 157.2 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 659.9 MiB, is not setup's)
  optimizer       AdamW foreach (inferred)
                                    configuration, not what executed

EVIDENCE  observed
  allocation site step 1 · RL/sglang-swa-kvpool-memory-saver-ignored/trainer.py:120 in main, allocated by
                  aten::zeros_like
                  256.1 MiB (partial: partial from arming)
                                    32 blocks, most often 16.0 MiB (16 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  9 more recorded entries with --verbose

COVERAGE
  allocation sites measured for 4 steps; of the 4 kept in the record: 3 covered, 1 partial from arming, 0 not covered; 3
  shown, 1 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.

Configuration bytes: not available (no model was bound)

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
    686852   686844 root    500.0 MiB  499.1 MiB  complete  $REPO/RL/...
c10 CPU and pinned allocations are also present in the host stream
host-memory analyses of pid 686852 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention, holders, holders; memsage report --verbose

=== MemSage native memory growth (pid 686852) ===
10.5 MiB grew in stacks with no code to charge (only the C and C++
 runtimes, Python, PyTorch, the CUDA driver or unreadable frames): not judged
Python objects may be among them, not judged: MemSage's checks lasted to the end of the capture
```

Key lines:

- `preflight: WARN` and `[warn] Generation engine awake during training`: the finding.
- "On rank 0's GPU, SGLang (process 687035) held 24.9 GiB at 4 of 4 training steps, 25.5 GiB at most; it
  can release its memory but did not.": the engine was asked to release (`/release_memory_occupation`)
  and kept its memory.
- The advice line names SGLang's `release_memory_occupation` / `resume_memory_occupation` and asks to
  check that the memory falls.
- GPU MEMORY (659.9 MiB tracked peak) is the small trainer's own memory; the engine's 24.9 GiB is outside
  it, which is why only B17 sees it.

### How MemSage points to the problem

The trainer's preflight report says, in one line, that the SGLang engine sharing the GPU held 24.9 GiB at every training step although it can release its memory, and that it did not. That moves the user's attention from the trainer that ran out of memory to the engine and its `/release_memory_occupation` call: the release was made, but the memory stayed. Comparing the engine's memory before and after a release, and which allocations sit inside the memory saver's region, then leads to the SWA KV pool that is created outside it, which is what the upstream fix changes. The report does not name the KV pool, `SWAKVPool`, or the dropped `enable_memory_saver` flag, and it needs the colocated job: the server alone under `memsage run` gives no finding.

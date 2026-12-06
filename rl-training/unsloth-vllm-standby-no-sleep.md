# Unsloth: `UNSLOTH_VLLM_STANDBY` with TRL 0.23 never puts the colocated vLLM engine to sleep

[← rl-training](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | RL training and rollout stacks |
| Application | unsloth 2025.10.12, unsloth_zoo 2025.10.13, TRL 0.23.0, vLLM 0.11.0, transformers 4.56.2, torch 2.8.0+cu128 |
| Upstream report | [unslothai/unsloth#3512](https://github.com/unslothai/unsloth/issues/3512) (closed); fixed by [unslothai/unsloth#3517](https://github.com/unslothai/unsloth/pull/3517) (merged 2025-11-04) |
| Fix / control | The same unsloth 2025.10.12 wheel with the diff of PR #3517 applied |
| MemSage status | Reported |

### Summary

With `UNSLOTH_VLLM_STANDBY=1`, the vLLM engine that Unsloth builds inside the GRPO training process
should release its memory while training runs and wake up for generation. With unsloth 2025.10.12 and
TRL 0.23.0 it never sleeps, with no error and no warning. The engine keeps its standby-sized share of
the card through every training step: 30.2 GB of device memory above the pre-load reading
(30,224,154,624 B to 30,255,611,904 B), against 0.26 GB (264,241,152 B to 295,698,432 B) with the fix,
3 of 3 runs per arm.

### Root cause

- TRL 0.23.0 (`trl/trainer/grpo_trainer.py`) wakes the colocated engine before generation and puts it to
  sleep after only `if self.args.vllm_enable_sleep_mode`, which defaults to False.
- unsloth 2025.10.12 (`unsloth/models/rl_replacements.py`) adds its own wake/sleep around
  `self.llm.generate` only `if 'wake_up()' not in function`, that is, only for TRL versions without the
  sleep code; and its generated `UnslothGRPOConfig` does not set the flag.
- With standby, unsloth_zoo's `vllm_utils.load_vllm` builds the engine with `enable_sleep_mode=True` and
  raises `gpu_memory_utilization` to a card-size value (0.8898 here). The engine can sleep, but nobody
  asks it to.

PR #3517 sets the flag in `unsloth/models/rl.py` for TRL >= 0.23.0:

```python
if os.environ.get('UNSLOTH_VLLM_STANDBY', '0') == '1': args.vllm_enable_sleep_mode=True
```

The issue thread does not show that the missing flag was the whole cause of the reporter's growth; this
case reproduces the mechanism the fix addresses.

### Reproduction

- GRPO with Unsloth's colocated vLLM engine (`fast_inference=True`) and `UNSLOTH_VLLM_STANDBY=1`.
- Model: a randomly initialized Qwen2 (hidden 256, 2 layers, vocabulary 512, 1,575,680 parameters,
  bf16), 32 fixed prompts, a length reward, 3 GRPO steps (batch 4, 4 generations, 32 completion
  tokens). vLLM fills its share with KV cache, so the engine's memory does not depend on model size.
- The workload records the engine's sleep state and device memory at the first loss computation of
  each step.
- Bug: unsloth 2025.10.12 as released. Control: the same wheel with PR #3517's diff.
- Deviations from the report: not Gemma-3-12B on an H100, and 3 steps instead of 200; the small
  training side fits next to the resident engine, so nothing runs out of memory, and the oracle is the
  engine's state and the training-phase device memory. xformers is blocked in both arms (it aborts on
  this Blackwell card). The requested `gpu_memory_utilization=0.3` is replaced by Unsloth's standby
  logic with 0.8898.
- Hardware/runtime: NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02; CPython 3.12.15.

### Measured impact

Without MemSage, 2026-11-13; device total 33,783,283,712 B; device memory above the pre-load reading:

| Arm | Runs | `vllm_enable_sleep_mode` | Engine asleep in training (steps 1-3) | Step 1 / 2 / 3 |
|---|---|---|---|---|
| bug | 3 | False | no, no, no | 30,224,154,624 B / 30,255,611,904 B / 30,255,611,904 B |
| fixed | 3 | True | yes, yes, yes | 264,241,152 B / 295,698,432 B / 295,698,432 B |

All three runs of an arm gave identical readings. In both arms the engine is awake right after each
generation call, so generation is the same; the arms differ only during training.

### Limitations

- A tiny model on a 32 GB card: the case shows the engine staying resident, not the reporter's growth
  over steps or the OOM.
- One version pair (unsloth 2025.10.12 with TRL 0.23.0); earlier TRL versions were not run.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` on the bug arm, with every default check, gives `WARN`: the
colocated-engine check (B17, `colocated_engine`) says the vLLM engine in the training process was built
with sleep enabled but stayed awake in the training steps, holding 27.9 GiB, with no sleep call seen.
Its advice names TRL's `GRPOConfig(vllm_enable_sleep_mode=True)`, the flag the upstream fix sets.

### How it was run

One bug launch, 2026-11-29: `memsage preflight --torch --no-auto-bind --steps 2 --seconds 1080` on the
GRPO workload, in a shortened form: vLLM in eager mode (`enforce_eager=True`), `TORCHDYNAMO_DISABLE=1`,
2 GRPO steps instead of 3, and not through the case's own controller. Launches with vLLM compilation and
CUDA-graph capture had not completed within the 20-minute limit; the eager launch took 2 min 12 s. The
workload reproduced under MemSage: engine awake at every probe; device memory in use 30,401,298,432 B at
step 1's training probe, against 290,390,016 B before the model load.

| | |
|---|---|
| MemSage | deep wheel |
| Python | CPython 3.12.15 |
| PyTorch | 2.8.0+cu128 |
| Libraries | unsloth 2025.10.12, unsloth_zoo 2025.10.13, TRL 0.23.0, vLLM 0.11.0, transformers 4.56.2 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

Not run for this case.

### memsage preflight report

2026-11-29, `memsage preflight --torch --no-auto-bind --steps 2` on the bug
arm (eager vLLM, `TORCHDYNAMO_DISABLE=1`). The full rendered report:

```text
preflight: WARN
  [warn] Generation engine awake during training
      The vLLM engine in this process (rank 0) was built with sleep enabled but is awake in 2 of 2 training steps, holding 27.9 GiB of GPU memory; no sleep call was seen.
      Checked over 1 step (1 microstep, 28.0 s).
      -> Have the trainer put the engine to sleep after each generation (vLLM: LLM.sleep() and wake_up(); TRL: GRPOConfig(vllm_enable_sleep_mode=True)), or build the engine without sleep and a smaller gpu_memory_utilization if it is meant to stay.
      note: GPU memory in use (rank 0, every process on the GPU, sampled): at most 28.3 GiB while the engine generated, 28.3 GiB at the training steps.
  [pass] Requested optimizations that did not run
      Attention ran a fused backend: aten::_scaled_dot_product_flash_attention (12 calls). The forward's products ran on bfloat16: aten::mm (128 calls), aten::addmm (36 calls).
      Checked over 1 step (1 microstep, 28.0 s).
      Not checked: requested optimizations — a backward built a graph of itself, so its operators cannot be told from a recomputation.
      note: torch 2.8.0+cu128 was observed, but the check was tested with torch 2.14.
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 1 (rank 0): libcublas.so.12 16.3 MiB.
      Where it was allocated:
        libcublas.so.12 16.3 MiB in 6 allocations (no symbols)
      Checked over 1 step (1 microstep, 28.0 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 1 step (1 microstep, 28.0 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (1 in all, 0.25 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Parameters the optimizer never changed

memsage · torch preflight · snapshot · rank 0 · <host> · overhead not measured
────────────────────────────────────────────────────────────────────────────
UNAVAILABLE  capture unavailable
GPU peak recorded; its detailed capture was not analysed (segmented_spool_uncertified)

IMPACT
  GPU growth      not judged        2 steps watched (too few steps)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      28,574.3 MiB      tracked peak 28,574.3 MiB at step 1 in backward; peak categories unavailable (step
                                    1's peak is setup's, shown outside the step); the highest tracked step peak: the
                                    detailed capture was not analysed; devices are never summed
  cuda:0 outside the step
                  28,567.8 MiB      tracked requested bytes, not in the step peaks; setup 28,567.8 MiB; load 28,563.2
                                    MiB at step 1, 27 times; evaluation 28,565.6 MiB at step 1 (closed by the next
                                    torch.autograd.grad)
    INPUT         28,563.8 MiB      100% of setup's peak
    call site     28,548.3 MiB      GPUModelRunner._allocate_kv_cache_tensors:3772 <-
                                    GPUModelRunner.initialize_kv_cache_tensors:392; INPUT; 100% of setup's peak; from
                                    step 1's startup record (setup's peak)
  optimizer       AdamW path unknown
                                    configuration, not what executed

EVIDENCE  observed
  allocation site step 1 · vllm/v1/worker/gpu_model_runner.py:3772 in _allocate_kv_cache_tensors, allocated by
                  aten::zeros
                  28,548.3 MiB (partial: partial from arming)
                                    2 × 14,274.2 MiB; allocated since the recording started before the first optimizer
                                    step, still live at the step-1 optimizer post-hook, process-wide; partial from
                                    arming
  3 more recorded entries with --verbose

COVERAGE
  step changes unavailable (unavailable: segmented_spool_uncertified)
  a private memory pool was in use; if it belongs to a CUDA graph, its replays make no allocator events and are not
  counted
  allocation sites measured for 2 steps; of the 2 kept in the record: 1 covered, 1 partial from arming, 0 not covered; 1
  shown, 0 of 16 MiB or more not shown (display limit 3), 1 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.

No PyTorch GPU use seen in 1 process that never imported torch (process-793567-effc744e6919): its section is in memsage report --verbose and --json.

Configuration bytes, read at close: end of training, after step 1
  trainable parameters, fp32 on cuda:0: 0.3 MiB (28 tensors)
    of which outside the bound optimizers: not measured, partial: an optimizer whose parameter groups are not a plain list
  frozen parameters, bf16 on cuda:0: 3.0 MiB (27 tensors)
  gradients on frozen parameters: none
  optimizer state: not read, partial: an optimizer whose parameter groups are not a plain list; an optimizer whose state is not a plain mapping
  storage bytes per device, each counted once; read in 0.00 s (sort 0.00 s), 55 items

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
    793174   793170 root      1.6 GiB    1.6 GiB  complete  eager.py ...
    793567   793566 exec      1.3 MiB  156.1 KiB  complete  /usr/bin/pip list
c10 CPU and pinned allocations are also present in the host stream

analyses of pid 793174 (root):
=== MemSage holders ===
Coverage: partial
When: mid-run, at 10.9 s, over the completed growth window's survivors (gc_ran)
code  (5 of 5 proven, allocated at <frozen runpy>:259 in _get_code_from_file)
  Holder        : function
str  (1 of 1 proven, allocated at <frozen runpy>:259 in _get_code_from_file)
  Holder        : dict.__doc__ -> frame.f_locals
                : ArgumentParser -> frame.parser
_ctypes.PyCPointerType  (1 of 1 proven, allocated at memsage/bridge/dead_references_native.py:86 in __init__)
  Holder        : dict[key] -> module ctypes._pointer_type_cache
                : tuple[*]
                : list[*]
                : and 1 more holder chain (see holders.json)
_ctypes.PyCFuncPtrType  (1 of 1 proven, allocated at ctypes/__init__.py:373 in __init__)
  Holder        : _FuncPtr
host-memory analyses of pid 793174 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention, holders; memsage report --verbose

=== MemSage native memory growth (pid 793174) ===
too few steps after step 2 to judge native growth (2 steps; growth is judged from the end of step 2 over at least 2 more)

analyses of pid 793567 (exec):
=== MemSage holders ===
Coverage: complete
PosixPath  (86 of 86 proven, allocated at /usr/lib/python3.12/pathlib.py:1169 in __new__)
  Root          : lru_cache of
                  pip._internal.metadata.base.BaseDistribution._metadata_cached
                : via functools._lru_cache_wrapper.cache -> tuple[*] ->
                  Distribution -> PosixPath
                : 1 of 4 climbed
  Holder        : list[*]
                : Distribution -> tuple[*]
                : PathDistribution -> Distribution
str  (86 of 86 proven, allocated at /usr/lib/python3.12/importlib/metadata/__init__.py:680 in children)
  No root       : nothing the walk can read holds it; highest: list[*] ->
                  PosixPath._raw_paths -> list[*] -> str
  Holder        : list[*] -> PosixPath._raw_paths
str  (86 of 86 proven, allocated at /usr/lib/python3.12/pathlib.py:404 in _parse_path)
  No root       : nothing the walk can read holds it; highest: list[*] ->
                  PosixPath._tail_cached -> list[*] -> str
  Holder        : list[*] -> PosixPath._tail_cached
list  (86 of 86 proven, allocated at /usr/lib/python3.12/pathlib.py:404 in _parse_path)
  No root       : nothing the walk can read holds it; highest: list[*] ->
                  PosixPath._tail_cached -> list
  Holder        : PosixPath._tail_cached -> list[*]
list  (86 of 86 proven, allocated at /usr/lib/python3.12/pathlib.py:359 in __init__)
  No root       : nothing the walk can read holds it; highest: list[*] ->
                  PosixPath._raw_paths -> list
  Holder        : PosixPath._raw_paths -> list[*]
list  (85 of 85 proven, allocated at /usr/lib/python3.12/importlib/metadata/_collections.py:21 in __missing__)
  No root       : nothing the walk can read holds it; highest: list
  Holder        : none observed
  Unexplained   : 85 of 85 sampled object(s) with 1 reference(s) no holder
                  explains
host-memory analyses of pid 793567 not shown (no finding, not judged, or information only): delayed frees, peak contributors, metadata tax, retention; memsage report --verbose
```

Key lines:

- `preflight: WARN` and `[warn] Generation engine awake during training`: the only finding.
- "The vLLM engine in this process (rank 0) was built with sleep enabled but is awake in 2 of 2 training
  steps, holding 27.9 GiB of GPU memory; no sleep call was seen.": the bug, the engine Unsloth built for
  standby never sleeps.
- The advice line names `LLM.sleep()` / `wake_up()` and `GRPOConfig(vllm_enable_sleep_mode=True)`, the
  flag PR #3517 sets.
- The GPU MEMORY call site, `GPUModelRunner._allocate_kv_cache_tensors:3772`, 28,548.3 MiB in 2 blocks:
  the engine's KV cache, the memory that stays resident.
- "Checked over 1 step" next to "2 of 2 training steps": the counts disagree; the finding does not
  depend on them. The rest of the report (holders of a `pip list` child, the GC check) is unrelated.

### Second launch with compilation on

One more bug launch, 2026-12-04, with the same command and eager vLLM but without
`TORCHDYNAMO_DISABLE`, so Unsloth compiles as it does by default. MemSage recorded torch inductor's
compile worker and its 24 forks next to the training process. It reached the 20-minute limit after 1 completed optimizer update, so the report
was read from the captures as the run left them.

- **B17** gives the same warning: "The vLLM engine in this process (rank None) was built with sleep
  enabled but is awake in 2 of 2 training steps, holding 27.8 GiB of GPU memory; no sleep call was
  seen."
- **Phase memory** (`memsage report --json`, check `phase_memory`): `pass` / `partial`, from the
  training process's 265 samples in its `train` phase, with the engine awake. Device memory in use
  (`device_used_bytes`) was 30,329,995,264 B at the first sample and at most 30,403,395,584 B. The
  compile worker's 24 forks, which never bound a model, are left out of the merge. The text report
  does not print a passing phase-memory check.

### How MemSage points to the problem

The report says directly that the vLLM engine in the training process was built with sleep enabled, is awake during training, holds 27.9 GiB, and that no sleep call was seen. Its advice names `LLM.sleep()` / `wake_up()` and TRL's `GRPOConfig(vllm_enable_sleep_mode=True)`. A user who checks that flag in their run finds it False although they asked Unsloth for standby, which is the exact flag the upstream fix sets. The report does not say why the flag is unset (the version check in Unsloth's TRL patching).

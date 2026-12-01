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
Its advice names TRL's `GRPOConfig(vllm_enable_sleep_mode=True)`, the flag the upstream fix sets. The
fixed arm was not rerun on this build.

### How it was run

One bug launch, 2026-11-29: `memsage preflight --torch --no-auto-bind --steps 2` on the GRPO workload,
in a shortened form: vLLM in eager mode (`enforce_eager=True`), `TORCHDYNAMO_DISABLE=1`, 2 GRPO steps
instead of 3, and not through the case's own controller. Launches with vLLM compilation and CUDA-graph
capture had not completed within the 20-minute limit; the eager launch took 2 min 12 s.

| | |
|---|---|
| MemSage | 1.0.0, MemSage build `3595f207` (deep wheel) |
| Python | CPython 3.12.15 |
| PyTorch | 2.8.0+cu128 |
| Libraries | unsloth 2025.10.12, unsloth_zoo 2025.10.13, TRL 0.23.0, vLLM 0.11.0, transformers 4.56.2 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### What MemSage reported on the bug

The workload reproduced under MemSage: engine awake at every probe; device memory in use
30,401,298,432 B at step 1's training probe, against 290,390,016 B before the model load. Verdict
`preflight: WARN`. B17:

```text
The vLLM engine in this process (rank 0) was built with sleep enabled but is awake in 2 of 2 training steps, holding 27.9 GiB of GPU memory; no sleep call was seen.
```

Note: "GPU memory in use (rank 0, every process on the GPU, sampled): at most 28.3 GiB while the engine
generated, 28.3 GiB at the training steps." Its advice names `LLM.sleep()` / `wake_up()` and
`GRPOConfig(vllm_enable_sleep_mode=True)`.

Other checks: pass (requested optimizations; GPU memory freed only by garbage collection); info (GPU
memory outside the PyTorch allocator, libcublas 16.3 MiB); not decided (parameters the optimizer never
changed); GPU growth not judged (2 steps).

### How MemSage points to the problem

The report says directly that the vLLM engine in the training process was built with sleep enabled, is awake during training, holds 27.9 GiB, and that no sleep call was seen. Its advice names `LLM.sleep()` / `wake_up()` and TRL's `GRPOConfig(vllm_enable_sleep_mode=True)`. A user who checks that flag in their run finds it False although they asked Unsloth for standby, which is the exact flag the upstream fix sets.

### Control

The fixed arm was not rerun on this build, so false alarms on the fixed program are not checked here.
On a MemSage development build of 2026-11-24 with B17's collector alone, one launch per arm gave
`WARN` on the bug (awake in 3 of 3 training steps, 27.8 GiB) and `PASS` on the fixed arm (asleep in 3
of 3), the latter recomputed from its recorded rows after a fix to the check.

### What the report does and does not say

- It names the engine, that it is awake during training, how much it holds, and the missing sleep
  call, and its advice points at the flag the fix sets. It does not say why the flag is unset (the
  version check in Unsloth's TRL patching).
- B17's text gives "2 of 2 training steps" next to "Checked over 1 step (1 microstep, 28.0 s)". The
  counts disagree; the finding does not depend on them.
- The run is a shortened form (eager vLLM, no TorchDynamo, 2 steps), one launch.
- Before B17 existed (MemSage build `e04d703d`, 2026-11-13), 3 bug and 3 control launches under
  `preflight --torch` reproduced the bug but no check reported it, and the phase memory view that
  separated the arms in MemSage's per-process samples was dropped from the merged report.

### Verification record

| Date | MemSage | Arm | Launches | Outcome |
|---|---|---|---|---|
| 2026-11-13 | build `e04d703d`, before B17 | bug / control | 3 / 3 | bug reproduced 3/3, not reported; control clean 3/3, no finding |
| 2026-11-24 | development build, B17 collector alone | bug / control | 1 / 1 | `WARN` / `PASS` |
| 2026-11-29 | build `3595f207`, every default check | bug | 1 | `WARN` (B17) |

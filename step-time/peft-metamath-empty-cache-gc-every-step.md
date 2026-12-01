# PEFT: the MetaMathQA training script calls `gc.collect()` and `torch.cuda.empty_cache()` after every step

[← step-time](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Training step time (memsage perf) |
| Application | PEFT v0.18.0 (`method_comparison/MetaMathQA/run.py`) with transformers 4.57.1, accelerate 1.11.0, torch 2.9.1+cu128 |
| Upstream report | [huggingface/peft#2894](https://github.com/huggingface/peft/pull/2894), "ENH: Improve MetaMath training script runtime", merged 2025-11-13 as `90d3fc05`, first released in v0.19.0 |
| Fix / control | v0.18.0's `run.py` with PR #2894's diff applied: no `gc.collect()`, `empty_cache()` every 10th step only |
| MemSage status | Reported |

### Summary

PEFT's MetaMathQA benchmark script called `torch_accelerator_module.empty_cache()` and then
`gc.collect()` after every optimizer step. `gc.collect()` walks every object the collector tracks (about
551,000 here) on the step thread while the GPU has nothing queued, and `empty_cache()` releases every
cached segment, which the next step allocates from the driver again. Here the median iteration was
155.75 ms against 43.53 ms with the fix (3.58x); 98.7 ms of each iteration was `gc.collect()` and
8.0 ms `empty_cache()`.

### Root cause

At the end of each training iteration in v0.18.0 (`run.py:302-303`):

```python
torch_accelerator_module.empty_cache()
gc.collect()
```

A full collection costs time in proportion to the tracked objects and was not needed for memory: the
PR measured the same reserved memory without it. `empty_cache()` returns unused segments to the driver
(`cudaFree`, which waits for queued work) and the next step `cudaMalloc`s them again: 71.7 segment
releases per iteration in the bug arm against 10.1 with the fix. The fix drops `gc.collect()` and calls
`empty_cache()` only when `step % 10 == 0`. The PR measured 250 steps: 108 s to 65 s from removing
`gc.collect()`, and 65 s to 50 s from emptying the cache every 10th step.

### Reproduction

- The script itself, unchanged, with upstream's LoRA rank-32 experiment, Qwen2.5-0.5B in place of the
  gated Llama-3.2-3B, 250 steps (the PR's measurement), one validation pass at the last step and
  `max_new_tokens` 1. Otherwise upstream's defaults: bfloat16, batch 4, max sequence length 768, AdamW
  lr 1e-4, cosine schedule, gradient clipping 1.0, eager. MetaMathQA and GSM8K at pinned revisions.
- Iteration times from the loop's own iterator; allocator counters from `torch.cuda.memory_stats()`;
  call counts and times of `empty_cache()` and `gc.collect()`. Iterations 11-250 assessed. One launch per
  arm.
- Bug: v0.18.0's `run.py` (equal to the fix's parent). Control: plus the fix.
- Hardware/runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), 24 CPUs, CPython 3.12.7.

### Measured impact

Without MemSage, 2026-11-29, iterations 11-250:

| | Bug | Fixed |
|---|---|---|
| Median iteration | 155.75 ms | 43.53 ms |
| Mean / p90 | 159.2 / 179.8 ms | 47.1 / 60.6 ms |
| `gc.collect()` per iteration | 1.00 call, 98.7 ms | 0 |
| `empty_cache()` per iteration | 1.00 call, 8.0 ms | 0.10 call, 1.2 ms |
| Segment releases / allocations per iteration | 71.7 / 71.7 | 10.1 / 10.1 |
| Peak reserved | 8,644 MiB | 9,044 MiB |
| Objects tracked by the collector | 551,362 | 551,323 |

`gc.collect()` alone is 63% of the bug arm's iteration. As in the PR, the fix's cost is reserved memory
(+400 MiB peak), not time.

### Limitations

- One launch per arm, one host.
- The model is smaller than the PR's Llama-3.2-3B, so `gc.collect()`'s fixed cost is a larger share of
  the step here than in the PR (there: 43 of 108 s).
- Another program held 1,270 MiB on the GPU before the bug reproduction launch.

## Part 2: MemSage report

### Verdict

**Reported.** On the one bug launch, `memsage perf` gives an `allocator` step-time verdict: 8% of each
step is in CUDA memory calls, and it names `run.py:302`, the per-step `torch.cuda.empty_cache()`. Its
headline is a pace finding: the GPU had no queued work for a median 77% of the step. These are memsage
perf (step time) findings, not memory findings. It does not name `gc.collect()`, the larger cost. The
fixed arm was not run under MemSage.

### How it was run

`memsage perf -q --steps 1000` on the script, one bug launch (81.2 s), 2026-11-29; the job ended on its
own after 250 steps. Report read with `memsage report --json`.

| | |
|---|---|
| MemSage | 1.0.0, MemSage build `3595f207` (a deep wheel with MemScope analysis) |
| Python | CPython 3.12.7 |
| PyTorch | 2.9.1+cu128 |
| Libraries | PEFT v0.18.0, transformers 4.57.1, datasets 4.4.1, accelerate 1.11.0, bitsandbytes 0.48.2 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### What MemSage reported on the bug

Judged 213 of 250 steps over 36.6 s; median iteration under MemSage 171.74 ms (+10%), 71.7 segment
releases per iteration. Shares: CUDA memory calls 8.3%, DataLoader wait 0%, CUDA sync and copy 1.8%,
other 89.8%. GPU busy 25%.

The `allocator` verdict:

```text
Each step spends 8% of its time in CUDA memory calls, cudaFree's wait for queued GPU work included; the caching allocator released 15,535 segments; run.py:302 calls torch.cuda.empty_cache() every step. Change to try: remove that torch.cuda.empty_cache() call (each call releases the cache the next step allocates again).
```

Pace finding (the headline): in 14 of 14 instrumented steps the process had no queued GPU work for at
least 20% of the step (median 77%); of those samples the step thread was in CUDA memory calls 8%,
inside operators 7%, elsewhere 84%. Python outside training: "nothing at 1% of step time or more".

### How MemSage points to the problem

The verdict sends the user to the line, `run.py:302`, that empties the CUDA cache every step, and the
pace finding says the GPU sits idle for most of each step while the training thread is doing something
other than running operators. Opening line 302 shows the `gc.collect()` call directly beneath it, on
the next line, which is where most of the missing time goes (98.7 ms of a 155.75 ms iteration measured
without MemSage). The report itself does not name `gc.collect()`, so finding that cost depends on the
user reading the code around the named line.

### Control

The fixed arm was not run under MemSage, so a false `allocator` verdict on the control was not checked.

### What the report does and does not say

- It names `empty_cache()` and its line, and the segment churn. It does not name `gc.collect()` at
  `run.py:303`: that time is in "other" and in the pace finding's "elsewhere 84%", and no `python_host`
  verdict names it. Of the Python stack sampler's 3,692 sample weight, 2,813 (76%) was unresolved. A
  likely but unconfirmed reason is that `gc.collect()` holds the GIL for its whole ~99 ms, so the
  sampler cannot read the step thread's frames.
- A user who follows only the advice targets the 8% that MemSage measured (that variant was not run);
  the PR's main gain, from removing `gc.collect()`, is not pointed at.
- The advice is to remove the call entirely; upstream kept it every 10th step to hold reserved memory
  down.

### Verification record

| Arm | `memsage perf` launches | Outcome |
|---|---|---|
| bug | 1 | `allocator` verdict naming `run.py:302`; pace finding |
| fixed | 0 | not run |

The workload under MemSage passed the same per-launch checks as the reproduction.

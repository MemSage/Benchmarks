# transformers: Trainer calls `torch.cuda.empty_cache()` every training step

[← performance](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Performance (memsage perf) |
| Application | transformers 4.41.2 with accelerate 0.30.1 on torch 2.9.1+cu128 |
| Upstream report | [huggingface/transformers#31372](https://github.com/huggingface/transformers/issues/31372), closed 2024-06-21; introduced by [PR #28769](https://github.com/huggingface/transformers/pull/28769), fixed by [PR #31530](https://github.com/huggingface/transformers/pull/31530) (2024-06-21); [PR #31546](https://github.com/huggingface/transformers/pull/31546) later added the opt-in `torch_empty_cache_steps` |
| Fix / control | transformers 4.41.2 with PR #31530's one-line removal applied |
| MemSage status | Reported |

### Summary

transformers 4.41.0 to 4.41.2 call `torch.cuda.empty_cache()` in `Trainer.training_step` after every
forward and before the backward. Each call returns the caching allocator's free segments to the driver
(`cudaFree`, which waits for the device), and the same step's backward allocates them again with
`cudaMalloc`. In the issue this made steps 5-6% slower (7% and 10% in a follow-up comment) with Phi-3
mini under DeepSpeed ZeRO-2. In this reproduction the median step was 244.29 ms against 224.03 ms with
the fix (+9.0%, 20.3 ms per step).

### Root cause

`Trainer.training_step` in 4.41.2 (`transformers/trainer.py:3237-3241`):

```python
with self.compute_loss_context_manager():
    loss = self.compute_loss(model, inputs)

del inputs
torch.cuda.empty_cache()
```

`empty_cache()` releases every cached segment with no live block at that point; the backward, the
optimizer step and the next forward then need that memory again. The allocator counters show it: 3.73
segments freed and 3.73 allocated per step in the bug arm, none in the control. PR #31530 deletes the
line. v4.40.2 does not contain the call; v4.42.0 contains both the call's introduction and the fix.

### Reproduction

- A real `Trainer.train()` job on one GPU: `LlamaForCausalLM`, random init, hidden 1024, 4 layers, 16
  heads, intermediate 4096, vocabulary 128,256 (Llama 3's), sdpa attention, 329 M parameters.
- Synthetic tokens, batch 8 x 1024, 240 steps, `adamw_torch`, bf16 autocast, no logging, saving,
  evaluation or DataLoader workers. Step time from `on_step_end` timestamps; iterations 11-240 assessed.
- Bug: 4.41.2 as released. Control: 4.41.2 with the call removed (nothing else changed; v4.42.x
  differs in many other places).
- The cost follows the bytes released and re-allocated, so the model was sized by a sweep: a large
  vocabulary (large logits temporaries) puts it in the issue's range.
- Deviations: one GPU, one process, no DeepSpeed (the issue: 8 GPUs under ZeRO-2).
- Hardware/runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.99.02, CUDA 12.8, 24 CPUs,
  CPython 3.12.7.

### Measured impact

Without MemSage, 2026-11-22, 3 launches per arm, alternating:

| | Bug (4.41.2) | Fixed (4.41.2 + #31530) |
|---|---|---|
| Median iteration, per launch | 243.06, 244.29, 244.86 ms | 222.88, 224.07, 224.03 ms |
| Median of the medians | 244.29 ms | 224.03 ms |
| Bug vs fixed | +9.0% | |
| `empty_cache()` calls per step | 1 | 0 |
| Segments freed / allocated per step | 3.73 / 3.73 | 0 / 0 |
| Allocator retries | 0 | 0 |
| Peak reserved | 23,898 MiB | 21,930 MiB |

A second run on 2026-11-23 gave 243.90 against 223.71 ms (+9.0%).

Model-size sweep (one launch per arm): 1024 x 8, vocab 8,192, batch 8 x 512: +0.5%; 2048 x 8, vocab
32,000, 4 x 1024: +1.0%; 1024 x 4, vocab 128,256, 4 x 1024: +5.6%; the case's size: +9.7%.

### Limitations

- Random weights and synthetic data: step time, not convergence, is measured.
- The control is 4.41.2 with the fix applied, not a release.
- The slowdown depends on the GPU and driver (the cost of `cudaFree`/`cudaMalloc`).

## Part 2: MemSage report

### Verdict

**Reported.** `memsage perf` gives an `allocator` performance verdict on every bug launch: CUDA memory
calls take 30.3-30.7% of the step, and the verdict names `transformers/trainer.py:3241` as calling
`torch.cuda.empty_cache()` every step, with the change to try "remove that torch.cuda.empty_cache()
call". These are memsage perf (step time) findings, not memory findings.

### How it was run

`memsage perf -q` on the Trainer job, 3 bug launches, 2026-11-23; the job ends by itself after 240
steps, before perf's default stop. CUDA memory calls 30.3%, 30.5% and 30.7% of step time, the
`allocator` verdict naming the site in each. On an earlier build (2026-11-22) the verdict
said "the program calls torch.cuda.empty_cache() every step" without the site, because every
`Trainer.train()` also calls it once before step 1 (accelerate's `release_memory`); the
later build names the per-step site.

| | |
|---|---|
| MemSage | with MemScope analysis and the deep provider |
| Python | CPython 3.12.7 |
| PyTorch | 2.9.1+cu128 |
| Libraries | transformers 4.41.2; accelerate 0.30.1 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

Not run for this case.

### memsage preflight report

Not run for this case.

### memsage perf report

2026-11-23, `memsage perf -q` on the bug arm, launch #0. The full rendered
report:

```text
240 steps of the optimizer source, 203 eligible over 49.6 s
Step time: 229–262 ms median (p90 229–262 ms) over 203 judged steps, without MemSage's own timed work (0.4% of step time); DataLoader wait 0.1%, CUDA sync and copy 47%, CUDA memory calls 30%, other 23%; GPU busy 98% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. Each step spends 30% of its time in CUDA memory calls, cudaFree's wait for queued GPU work included; the caching allocator released 761 segments; transformers/trainer.py:3241 calls torch.cuda.empty_cache() every step. Change to try: remove that torch.cuda.empty_cache() call (each call releases the cache the next step allocates again).
CUDA sync and copy: 47% of step time; calls per step: cudaStreamSynchronize 4, cudaMemcpyAsync 4; longest sites: transformers/trainer.py:2221 (Trainer._inner_training_loop) cudaStreamSynchronize 16.1 s, accelerate/utils/operations.py:158 (send_to_device) cudaStreamSynchronize 7.03 s; coverage: imports_patched; build Torch 2.9.1+cu128 (CUDA 12.8) not verified
CUDA memory calls: 30% of step time; 0 allocator retries and 761 segment releases in 203 judged steps; torch.cuda.empty_cache() 203 calls
MemSage's own timed work, taken out of the steps: 0.42% of step time (at most 5%; 207 ms: optimizer_step_post 158 ms, backward_boundary 20.7 ms, operation_entry 9.47 ms, …); estimated work left in them: 0.07% (at most 1%; CUDA hooks 5.35 ms, allocator tracing (estimated) 23.5 ms, pace callback 3.86 ms); a share can read up to 0.4% of itself high where that work overlapped time the host had spare; hook work on other threads: 39.7 µs
Per optimizer step on this rank: batches 1 (178 steps), 0 (13 steps), 2 (12 steps); backward calls 1 (203 steps); rows 8 (178 steps), 16 (12 steps) (over 203 judged steps).
Rows unknown in 13 steps (no_dataloader_batches 13)
GPU queue (pace window, 16 instrumented steps), cuda:0: this process had no queued work median 8% (step thread in memory calls 33%, DataLoader 1%, sync 0%), queued incl. markers 92%; instrumented steps +0.3% against plain
cuda:0: no GPU-queue finding (no_finding).
cuda:0: the host was in a launch call with all earlier work finished in median 0% of the step's samples, counted within no queued work (an upper bound: a launch can start its work before it returns).
cuda:0: timing bias (no-queued share of the faster samples minus the slower, by sampler delay) median +4 points over 16 steps, range -8 to +8; measured, not a gate.
NVML: all 9 samples in the series bins overlapping the window were this job's alone.
```

Key lines:

- "CUDA memory calls 30%" of step time, against 0.1% DataLoader wait: the allocator is the performance
  cost.
- "1. Each step spends 30% of its time in CUDA memory calls ... the caching allocator released 761
  segments; transformers/trainer.py:3241 calls torch.cuda.empty_cache() every step. Change to try:
  remove that torch.cuda.empty_cache() call": the verdict names the line and the fix.
- "torch.cuda.empty_cache() 203 calls" in 203 judged steps: once per step.
- "no queued work median 8% (step thread in memory calls 33% ...)": the GPU stays busy, so the cost
  shows as `cudaFree` waiting, not as GPU idle time.

### memsage perf report: rerun on main, 2026-12-06

`memsage perf` on the bug, one run, with MemSage built from memsage-core `main` at `9c3c953b3` (CUDA 12.8 toolkit) and run on 2026-12-06 on torch 2.9.1+cu128; the job's 240 steps end the run. The headline changed: it is now "No bottleneck shown", because this process had GPU work queued for a median 92% of the step. The CUDA memory calls, 31% of step time, naming `transformers/trainer.py:3241`, are still measured and listed under it as item 1, but this build no longer calls them the bottleneck. The control was not run on this build. Key lines:

```text
No bottleneck shown: CUDA memory calls, 31% of step time, was measured, but in the pace window this process had GPU work queued for a median 92% of the step on cuda:0, so shortening it may not shorten the step.
240 steps of the optimizer source, 203 eligible over 49.4 s
Step time: 229–262 ms median (p90 229–262 ms) over 203 judged steps, without MemSage's own timed work (0.4% of step time); DataLoader wait 0.1%, CUDA sync and copy 47%, CUDA memory calls 31%, other 22%; GPU busy 98% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. Each step spends 31% of its time in CUDA memory calls, cudaFree's wait for queued GPU work included; the caching allocator released 761 segments; transformers/trainer.py:3241 calls torch.cuda.empty_cache() every step. Change to try: remove that torch.cuda.empty_cache() call (each call releases the cache the next step allocates again).
cuda:0: no GPU-queue finding (no_finding).
```

### How MemSage points to the problem

The report says that about 30% of each step is spent in CUDA memory calls and names the line, `transformers/trainer.py:3241`, that calls `torch.cuda.empty_cache()` every step, with "remove that call" as the change to try. Opening that line shows the unconditional call in `Trainer.training_step`, and removing it is exactly the upstream fix (PR #31530). On transformers versions that have it, the opt-in `torch_empty_cache_steps` keeps the call only when wanted. The report does not show the size of the gain: the 30% includes `cudaFree`'s wait for queued GPU work, which the step otherwise spends at its next synchronization, so removing the call shortened the median step from 244.29 to 224.03 ms (8.3%, Part 1), not by 30%.

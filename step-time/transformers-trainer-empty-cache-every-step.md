# transformers: Trainer calls `torch.cuda.empty_cache()` every training step

[← step-time](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Training step time (memsage perf) |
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

**Reported.** `memsage perf` gives an `allocator` step-time verdict on every bug launch: CUDA memory
calls take 30.3-30.7% of the step, and the verdict names `transformers/trainer.py:3241` as calling
`torch.cuda.empty_cache()` every step, with the change to try "remove that call". On every fixed launch
it gives no verdict. These are memsage perf (step time) findings, not memory findings.

### How it was run

`memsage perf -q` on the Trainer job, 3 launches per arm, 2026-11-23; reports read with `memsage
report --json`. The job ends by itself after 240 steps, before perf's default stop.

| | |
|---|---|
| MemSage | 1.0.0, MemSage build `3f0e6884`, with MemScope analysis and the deep provider |
| Python | CPython 3.12.7 |
| PyTorch | 2.9.1+cu128 |
| Libraries | transformers 4.41.2 (bug) / 4.41.2 + PR #31530 (fixed); accelerate 0.30.1 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### What MemSage reported on the bug

| | Bug |
|---|---|
| Median iteration, without MemSage, same run | 242.74, 243.90, 244.88 ms |
| A (CUDA memory calls) | 30.3, 30.5, 30.7% |
| Verdict | `allocator`, 3/3, naming the call site |

The verdict ends:

```text
…/transformers/trainer.py:3241 calls torch.cuda.empty_cache() every step.
```

On the earlier MemSage build `495fd287` (2026-11-22), the same split was recorded: A 30.2-30.7%, all of
it `cudaFree`, 3.75 calls per step, 761 segment releases over 203 judged steps, 0 retries; and the
verdict, verbatim:

```text
Each step spends 31% of its time in CUDA memory calls; the caching allocator released 761 segments; the program calls torch.cuda.empty_cache() every step. At most 31% shorter steps. Change to try: remove the torch.cuda.empty_cache() calls (each call releases the cache the next step allocates again).
```

That build said "the program" instead of the site because every `Trainer.train()` has a second
`empty_cache()` call, once before step 1 in accelerate's `release_memory`; its site table held
`trainer.py:3241` with 240 calls against 1. Build `3f0e6884` names the site.

### How MemSage points to the problem

The report says that about 30% of each step is spent in CUDA memory calls and names the line, `transformers/trainer.py:3241`, that calls `torch.cuda.empty_cache()` every step, with "remove that call" as the change to try. Opening that line shows the unconditional call in `Trainer.training_step`, and removing it is exactly the upstream fix (PR #31530). On transformers versions that have it, the opt-in `torch_empty_cache_steps` keeps the call only when wanted.

### Control

Fixed arm, 3 launches on `3f0e6884`: median iterations 222.52, 223.71, 223.88 ms without MemSage;
A 0.0%; no verdict, 3/3. (On `495fd287`: A 0.0%, S 94.5-95.2%, no verdict, 3/3.)

### What the report does and does not say

- It names the call and the line, and the right change. It does not show the size of the gain: the
  earlier build's "at most 31% shorter steps" overstated the measured 8.3%, because `cudaFree` waits
  for queued GPU work that the control waits for at its existing synchronization instead (bug S 48% +
  A 31% against control S 95%). The newer build's verdict no longer gives an "at most" figure.
- GPU busy was unavailable (`process_unverified`) in the launches, because other users' processes
  were visible on the shared GPU; no GPU-bound context was given. On `3f0e6884`, 9 of 177 GPU samples
  saw another user's process.
- With a smaller model (65.7 ms steps), perf judged neither arm: its timed callback work was 2.04% (bug)
  and 1.42% (fixed) of the step, over its 1% limit. On this host a Trainer job needs steps of roughly
  150 ms or more to be judged.

### Verification record

| Date | MemSage | Arm | `memsage perf` launches | Outcome |
|---|---|---|---|---|
| 2026-11-22 | build `495fd287` | bug / fixed | 3 / 3 | `allocator` verdict without the site 3/3 / no verdict 3/3 |
| 2026-11-23 | build `3f0e6884` | bug / fixed | 3 / 3 | `allocator` verdict naming `trainer.py:3241` 3/3 / no verdict 3/3 |
| 2026-11-23 | a development build (`255da962`) | bug / fixed | 1 / 1 | the same verdicts |

The workload under MemSage matched its arm in every launch (medians within 1% of the unmonitored runs).

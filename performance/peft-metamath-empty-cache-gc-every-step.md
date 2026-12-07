# PEFT: the MetaMathQA training script calls `gc.collect()` and `torch.cuda.empty_cache()` after every step

[← performance](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Performance (memsage perf) |
| Application | PEFT v0.18.0 (`method_comparison/MetaMathQA/run.py`) with transformers 4.57.1, accelerate 1.11.0, torch 2.9.1+cu128 |
| Upstream report | [huggingface/peft#2894](https://github.com/huggingface/peft/pull/2894), "ENH: Improve MetaMath training script runtime", merged 2025-11-13 as `90d3fc05`, first released in v0.19.0 |
| Fix / control | v0.18.0's `run.py` with PR #2894's diff applied: no `gc.collect()`, `empty_cache()` every 10th step only |
| MemSage status | Detected |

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

**Detected.** On memsage-core main `089e4370` (2026-12-06), with the workload at 1,000 steps, `memsage perf` on the bug arm finds that 8% of each step is in CUDA memory calls and names `run.py:302`, the per-step `torch.cuda.empty_cache()`. That finding is item 1 under a pace headline (the GPU waits for the host, no queued GPU work for a median 75% of the step), with the memory calls as "also measured". The fixed arm, judged over 963 steps and 51.3 s, has neither: its headline is "Bottleneck: not known". One launch per arm. At 250 steps the fixed arm spanned only about 12 s, under perf's 30 s minimum, and was not judged; 1,000 steps let it be judged. These are memsage perf (step time) findings, not memory findings. It still does not name `gc.collect()`, the larger cost.

Earlier, at 250 steps (2026-11-29): On the one bug launch, `memsage perf` gives an `allocator` performance verdict: 8% of each
step is in CUDA memory calls, and it names `run.py:302`, the per-step `torch.cuda.empty_cache()`. Its
headline is a pace finding: the GPU had no queued work for a median 77% of the step. These are memsage
perf (step time) findings, not memory findings. It does not name `gc.collect()`, the larger cost.

### How it was run

`memsage perf -q --steps 1000` on the script, one bug launch (81.2 s), 2026-11-29; the job ended on its
own after 250 steps. Median iteration under MemSage 171.74 ms (+10% on the 155.75 ms without it), 71.7
segment releases per iteration.

| | |
|---|---|
| MemSage | a deep wheel with MemScope analysis |
| Python | CPython 3.12.7 |
| PyTorch | 2.9.1+cu128 |
| Libraries | PEFT v0.18.0, transformers 4.57.1, datasets 4.4.1, accelerate 1.11.0, bitsandbytes 0.48.2 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### memsage run report

Not run for this case.

### memsage preflight report

Not run for this case.

### memsage perf report

2026-11-29, `memsage perf -q --steps 1000` on the bug arm. Excerpt as
recorded: the run's own copy of the report was not kept; this is the report text kept with the case's
review, which ends after the pace lines (the case records the cut lines as an NVML line and "Python
outside training (sampled): nothing at 1% of step time or more").

```text
Bottleneck: the GPU waits for the host; in the pace window this process had no queued GPU work for a median 77% of the step on cuda:0, with the step thread mostly in code outside operators. Also measured: CUDA memory calls, 8% of step time.
250 steps of the optimizer source, 213 eligible over 36.6 s
Step time: 164–197 ms median (p90 164–197 ms) over 213 judged steps, without MemSage's own timed work (0.5% of step time); DataLoader wait 0%, CUDA sync and copy 2%, CUDA memory calls 8%, other 90%; GPU busy 25% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. Each step spends 8% of its time in CUDA memory calls, cudaFree's wait for queued GPU work included; the caching allocator released 15,535 segments; run.py:302 calls torch.cuda.empty_cache() every step. Change to try: remove that torch.cuda.empty_cache() call (each call releases the cache the next step allocates again).
CUDA sync and copy: 2% of step time; calls per step: cudaStreamSynchronize 6, cudaMemcpyAsync 7; longest sites: run.py:227 (train) cudaStreamSynchronize 647 ms; coverage: imports_patched; build Torch 2.9.1+cu128 (CUDA 12.8) not verified
CUDA memory calls: 8% of step time; 0 allocator retries and 15,535 segment releases in 213 judged steps; torch.cuda.empty_cache() 213 calls
MemSage's own timed work, taken out of the steps: 0.47% of step time (at most 5%; 171 ms: optimizer_step_post 157 ms, backward_boundary 10.3 ms, empty_cache 3.03 ms, …); estimated work left in them: 0.45% (at most 1%; CUDA hooks 14.3 ms, allocator tracing (estimated) 125 ms, pace callback 20.1 ms, Python samples 3.69 ms); a share can read up to 0.5% of itself high where that work overlapped time the host had spare; hook work on other threads: 159 µs
Per optimizer step on this rank: 0 batches, 1 backward call (all 213 judged steps).
Rows unknown in 213 steps (no_dataloader_batches 213)
GPU queue (pace window, 16 instrumented steps), cuda:0: this process had no queued work median 77% (step thread in memory calls 8%, DataLoader 0%, sync 0%), queued incl. markers 22%; instrumented steps -0.7% against plain
cuda:0: in the pace window (steps 5-36), in 14 of 14 instrumented steps this process had no queued work on its streams for at least 20% of the step (median 77%, sampled).
cuda:0: of the samples with no queued work, the step thread was observed in CUDA memory calls 8% (see Allocator stalls), in the DataLoader 0% (see DataLoader wait), in CUDA sync and copy 0% (see CUDA sync and copy), inside operators 7%, elsewhere 84%.
cuda:0: the host was in a launch call with all earlier work finished in median 1% of the step's samples, counted within no queued work (an upper bound: a launch can start its work before it returns).
cuda:0: timing bias (no-queued share of the faster samples minus the slower, by sampler delay) median +42 points over 16 steps, range +23 to +52; measured, not a gate.
[...]
```

Key lines:

- "Bottleneck: the GPU waits for the host; ... no queued GPU work for a median 77% of the step on cuda:0,
  with the step thread mostly in code outside operators. Also measured: CUDA memory calls, 8%".
- "1. Each step spends 8% of its time in CUDA memory calls ... released 15,535 segments; run.py:302 calls
  torch.cuda.empty_cache() every step. Change to try: remove that torch.cuda.empty_cache() call": the
  verdict names the line.
- "of the samples with no queued work, the step thread was observed in CUDA memory calls 8% ... inside
  operators 7%, elsewhere 84%": the larger cost, `gc.collect()` on the next line (`run.py:303`), is in
  "elsewhere" and in the 90% "other", and is not named.

### memsage preflight report: rerun on main, 2026-12-06

`memsage preflight --torch --seconds 600` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-06; 130 of 250 steps ran within the limit. This is not the mode for the step-time bug, which it does not name. It found a different problem: a delayed free in `run.py`. `outputs = model(...)` keeps the bf16 logits referenced through `backward()`, the step's peak (MemSage names `outputs['logits']` as the holder; 527.4 MiB at most), although the loss has already saved its own fp32 copy. Without MemSage (40 steps), `del outputs` right after `loss = outputs.loss` lowers peak allocated from 6,881.1 to 6,331.8 MiB (−8%), with the same loss. PEFT's main branch still has this code. Key lines:

```text
preflight: WARN
  Model bound automatically: PeftModelForCausalLM and AdamW (custom loop).
  [warn] GPU memory held across a peak after its last use
      527.4 MiB of GPU memory stayed allocated across the peak of step 21 (6,863.2 MiB) after its last observed use:
  527.4 MiB, last used by aten::to in the forward of step 21; its release was requested outside forward, backward and the optimizer step of step 22; holder unknown (not searched for after its last use); allocated at modeling_qwen2.py:463 in forward (aten::mm)
  423.1 MiB, last used by aten::to in the forward of step 2; its release was requested outside forward, backward and the optimizer step of step 3; held by outputs['logits'] (run.py, in train); allocated at modeling_qwen2.py:463 in forward (aten::mm)
  418.5 MiB, last used by aten::to in the forward of step 22; its release was requested outside forward, backward and the optimizer step of step 23; holder unknown (not searched for after its last use); allocated at modeling_qwen2.py:463 in forward (aten::mm)
  and 13 more
      Checked over 130 steps (8 min 57 s).
```

### memsage perf report: rerun on main, 2026-12-06

`memsage perf` on the bug, one run, with MemSage built from memsage-core `main` at `9c3c953b3` (CUDA 12.8 toolkit) and run on 2026-12-06 on torch 2.9.1+cu128; the job's 250 steps end the run. The same `allocator` verdict naming `run.py:302`'s `empty_cache()`, at 7% of step time; the GPU queue was not judged on this run. `gc.collect()` is still not named: 76% of the Python sampler's weight could not be attributed (a share in the report's JSON output that its text does not print). The control was not run on this build. Key lines:

```text
Likely bottleneck: CUDA memory calls, 7% of step time. The GPU queue was not judged (too_few_steps).
250 steps of the optimizer source, 213 eligible over 50.9 s
Step time: 197–229 ms median (p90 262–328 ms) over 213 judged steps, without MemSage's own timed work (0.5% of step time); DataLoader wait 0%, CUDA sync and copy 0.3%, CUDA memory calls 7%, other 93%; GPU busy 25% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. Each step spends 7% of its time in CUDA memory calls, cudaFree's wait for queued GPU work included; the caching allocator released 15,535 segments; run.py:302 calls torch.cuda.empty_cache() every step. Change to try: remove that torch.cuda.empty_cache() call (each call releases the cache the next step allocates again).
cuda:0: no GPU-queue finding (too_few_steps).
```

### memsage perf report: both arms on main, 2026-12-06

MemSage built from memsage-core `main` at `089e4370` (it includes memsage-core#1146, which keeps perf's step source when the capture manifest is trimmed), run on 2026-12-06 on torch 2.9.1+cu128. `memsage perf -q --steps 2000`, one launch per arm, with the job at 1,000 steps (raised from 250 so that the fixed arm, about 50 ms a step under MemSage, spans perf's 30 s minimum); the job ends the run. Without MemSage on the same day: median iteration 155.22 ms against 43.84 ms (3.54x). Key lines:

Bug:

```text
Bottleneck: the GPU waits for the host; in the pace window this process had no queued GPU work for a median 75% of the step on cuda:0, with the step thread mostly in code outside operators. Also measured: CUDA memory calls, 8% of step time. (MemSage's own cost may be part of it; see the warnings.)
1,000 steps of the optimizer source, 963 eligible over 161.4 s
Step time: 164–197 ms median (p90 164–197 ms) over 963 judged steps, without MemSage's own timed work (0.5% of step time); DataLoader wait 0%, CUDA sync and copy 2%, CUDA memory calls 8%, other 90%; GPU busy 28% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. Each step spends 8% of its time in CUDA memory calls, cudaFree's wait for queued GPU work included; the caching allocator released 70,498 segments; run.py:302 calls torch.cuda.empty_cache() every step. Change to try: remove that torch.cuda.empty_cache() call (each call releases the cache the next step allocates again).
```

Fixed:

```text
Bottleneck: not known (no host cause reached its threshold, and in the pace window this process had GPU work queued for a median 77% of the step on cuda:0). (MemSage's own cost may be part of it; see the warnings.)
1,000 steps of the optimizer source, 963 eligible over 51.3 s
Step time: 49.2–57.3 ms median (p90 65.5–81.9 ms) over 963 judged steps, without MemSage's own timed work (1% of step time); DataLoader wait 0%, CUDA sync and copy 7%, CUDA memory calls 4%, other 90%; GPU busy 78% (a graphics process, such as a display server, also used the device; its rendering is in this share)
```

### memsage perf report: bug only, after a MemSage report fix, 2026-12-06

One more `memsage perf` run of the bug, with the same 250-step workload, command and torch
2.9.1+cu128 as the `9c3c953b3` rerun above, but with MemSage built from memsage-core `main` at
`7d1c9638a` (CUDA 12.8 toolkit), a later build than the `089e4370` runs above. That build includes a
report fix: before it, the "Python outside training" table printed only "nothing at 1% of step time
or more" when no code reached 1%, and hid the unattributed share. It now prints that share, "78% in
long native calls, caller unresolved": of what the Python sampler recorded outside training, 78% was
in native calls whose Python caller it could not resolve. The report still does not name
`gc.collect()`, the cost measured without MemSage. The `empty_cache()` finding at `run.py:302` is 8%
of step time (7% in the `9c3c953b3` rerun); as in the `089e4370` runs, the GPU queue was judged, so
the headline is the pace finding, with the memory calls as "also measured". The control was not run
on this build. Key lines (paths shortened):

```text
Bottleneck: the GPU waits for the host; in the pace window this process had no queued GPU work for a median 77% of the step on cuda:0, with the step thread mostly in code outside operators. Also measured: CUDA memory calls, 8% of step time.
250 steps of the optimizer source, 213 eligible over 37.8 s
1. Each step spends 8% of its time in CUDA memory calls, cudaFree's wait for queued GPU work included; the caching allocator released 15,535 segments; run.py:302 calls torch.cuda.empty_cache() every step. Change to try: remove that torch.cuda.empty_cache() call (each call releases the cache the next step allocates again).
Python outside training (sampled, 1,336 samples in 213 judged steps): no code named at 1% of step time or more.
  78% in long native calls, caller unresolved
```

### How MemSage points to the problem

The verdict sends the user to the line, `run.py:302`, that empties the CUDA cache every step, and the
pace finding says the GPU sits idle for most of each step while the training thread is doing something
other than running operators. Opening line 302 shows the `gc.collect()` call directly beneath it, on
the next line, which is where most of the missing time goes (98.7 ms of a 155.75 ms iteration measured
without MemSage). The report itself does not name `gc.collect()`, so finding that cost depends on the
user reading the code around the named line; a user who follows only the advice targets the 8% that
MemSage measured.

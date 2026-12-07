# transformers: a slow tokenizer rebuilds its added-token map for every token it converts

[← performance](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Performance (memsage perf) |
| Application | transformers at `ad032352` (5.10.0.dev0, the fix's first parent); torch 2.9.1+cu128, accelerate 1.13.0, tokenizers 0.22.2 |
| Upstream report | [huggingface/transformers#46315](https://github.com/huggingface/transformers/issues/46315) (transformers 5.9.0, closed by the fix); introduced by [PR #40936](https://github.com/huggingface/transformers/pull/40936); fixed by [huggingface/transformers#46323](https://github.com/huggingface/transformers/pull/46323) (merged 2026-06-03 as `d3f05911`, first released in v5.11.0) |
| Fix / control | The same tree with `d3f05911`'s diff applied (one file, +7 -2) |
| MemSage status | Detected |

### Summary

In transformers v5, a slow (Python) tokenizer's `convert_tokens_to_ids` looks each token up through the
`added_tokens_encoder` property, which rebuilds and re-sorts a dict of every added token on each access,
up to twice per token. Converting T tokens with N added tokens costs O(T x N x log N) instead of O(T).
Training that tokenizes in the collator, with the default `dataloader_num_workers=0`, pays this on the
step thread every batch. In the case's workload (1,000 added tokens) the median step was 468.5 ms
against 72.2 ms with the fix (6.49x), and the collator alone 405.7 ms against 3.5 ms (115x).

### Root cause

At `ad032352`, `_convert_token_to_id_with_added_voc` (`tokenization_python.py`) reads
`self.added_tokens_encoder` up to twice per token (`token in ...`, then `...[token]`). The property
returns

```python
{k.content: v for v, k in sorted(self._added_tokens_decoder.items(), ...)}
```

a new sorted dict of all added tokens on every access, for every token, added or not. The cached
`self._added_tokens_encoder`, which v4 read here, is still maintained in v5; the fix reads it again.
The issue's table for one 200-token sequence: 0.06 ms (v4.57.6) against 146 ms (v5.9.0) at N = 1,000,
and 0.09 ms against 3.7 s at N = 20,000.

### Reproduction

- `BertForMaskedLM`, random init, with bert-base-chinese's config (12 layers, hidden 768), fp32,
  Trainer's default AdamW, one GPU.
- bert-base-chinese's slow tokenizer (`BertTokenizerLegacy`) with the 1,000 CJK characters from U+4E00
  added by `add_tokens`, as in the issue's reproduction (which adds 5,000); the added-token map has
  1,005 entries.
- A map-style dataset of raw text (126 CJK characters per sample); the collator tokenizes each batch
  (`max_length=128`) and applies `DataCollatorForLanguageModeling`. Batch 16, `num_workers` 0,
  `OMP_NUM_THREADS=1`. 60 steps per launch, one launch per arm.
- Bug: `ad032352`. Control: plus the fix. The issue's 5.9.0 was not run.
- Hardware/runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.99.02, 24 CPUs, CPython 3.12.7.

### Measured impact

Without MemSage, 2026-11-29:

| Launch | Median step | Collator per step (share) | Collator alone |
|---|---:|---:|---:|
| bug | 468.5 ms | 403.4 ms (86%) | 405.7 ms |
| fixed | 72.2 ms | 4.1 ms (6%) | 3.5 ms |

A pilot of 40 steps per arm gave bug 473 ms (collator 408 ms, 86%) and fixed 72 ms (3.9 ms, 5.5%). A
CPU probe of the collator (16 x 128 tokens) gave 76 / 191 / 412 ms for the bug at N = 200 / 500 /
1,000, and 3.3-3.6 ms for the fix at each.

### Limitations

- One launch per arm, one GPU, one batch shape, N = 1,000; the cost grows with N.
- Another program used the GPU before two of the three launches (bug reproduction, MemSage launch);
  their numbers agree with the pilot's.

## Part 2: MemSage report

### Verdict

**Detected.** On memsage-core main `089e4370` (2026-12-06), `memsage perf` gives the `dataloader` verdict (DataLoader wait 86%, no workers, step thread CPU-busy) in 3 of 3 bug launches, and no `dataloader` verdict in 3 of 3 fixed launches (their DataLoader wait 4-5%; their headline is "Bottleneck: GPU work"). These are memsage perf (step time) findings, not memory findings. Its advice, worker processes, is not the upstream fix, which is in the tokenizer's lookup.

Earlier (2026-11-29): On the one bug launch, `memsage perf` gives a `dataloader` performance verdict: each step
waits 87% of its time for the DataLoader, which has no workers, with the step thread busy on the CPU
the whole time it waits. These are memsage perf (step time) findings, not memory findings. Its advice,
worker processes, is not the upstream fix, which is in the tokenizer's lookup.

### How it was run

`memsage perf -q` on the workload, one bug launch, 2026-11-29; perf stopped it at its default limit (125
eligible steps when 60 s had passed).

| | |
|---|---|
| MemSage | a deep wheel with MemScope analysis |
| Python | CPython 3.12.7 |
| PyTorch | 2.9.1+cu128 |
| Libraries | transformers `ad032352`; accelerate 1.13.0; tokenizers 0.22.2 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

Not run for this case.

### memsage preflight report

Not run for this case.

### memsage perf report

2026-11-29, `memsage perf -q` on the bug arm. The full rendered report:

```text
Bottleneck: waiting for data (step thread CPU-busy), 87% of step time; in the pace window this process had no queued GPU work for a median 87% of the step on cuda:0.
163 steps of the optimizer source, 125 eligible over 60.0 s; stopped: 100 eligible steps over at least 60 s
Step time: 459–524 ms median (p90 459–524 ms) over 125 judged steps, without MemSage's own timed work (0.2% of step time); DataLoader wait 87%, CUDA sync and copy 11%, CUDA memory calls 0%, other 3%; GPU busy 14% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. Each step waits 87% of its time for DataLoader 1 (no workers); GPU busy 14% (mean of 60 samples) (a graphics process, such as a display server, also used the device; its rendering is in this share) during these steps' time range. At most 87% shorter steps. While the step waited, the step thread was running or ready to run 100% of the time. Change to try: use worker processes (num_workers > 0) (it has no workers).
CUDA sync and copy: 11% of step time; calls per step: cudaStreamSynchronize 6, cudaMemcpyAsync 6; longest sites: transformers/trainer.py:1748 (Trainer._run_epoch) cudaStreamSynchronize 5.93 s, transformers/tokenization_utils_base.py:786 (BatchEncoding.to) cudaStreamSynchronize 455 ms; coverage: imports_patched; build Torch 2.9.1+cu128 (CUDA 12.8) not verified
CUDA memory calls: 0% of step time; 0 allocator retries and 0 segment releases in 125 judged steps
MemSage's own timed work, taken out of the steps: 0.23% of step time (at most 5%; 135 ms: optimizer_step_post 98.8 ms, operation_entry 17.8 ms, dataloader_next 11.3 ms, …); estimated work left in them: 0.06% (at most 1%; CUDA hooks 1.21 ms, allocator tracing (estimated) 22.9 ms, pace callback 3.61 ms, Python samples 5.32 ms); a share can read up to 0.2% of itself high where that work overlapped time the host had spare; hook work on other threads: 26 ns
Per optimizer step on this rank: batches 1 (121 steps), 0 (2 steps), 2 (2 steps); backward calls 1 (125 steps); rows 16 (121 steps), 32 (2 steps) (over 125 judged steps).
Rows unknown in 2 steps (no_dataloader_batches 2)
GPU queue (pace window, 16 instrumented steps), cuda:0: this process had no queued work median 87% (step thread in memory calls 0%, DataLoader 100%, sync 0%), queued incl. markers 13%; instrumented steps +0.3% against plain
cuda:0: in the pace window (steps 5-36), in 14 of 14 instrumented steps this process had no queued work on its streams for at least 20% of the step (median 87%, sampled).
cuda:0: of the samples with no queued work, the step thread was observed in CUDA memory calls 0% (see Allocator stalls), in the DataLoader 100% (see DataLoader wait), in CUDA sync and copy 0% (see CUDA sync and copy), inside operators 0%, elsewhere 0%.
cuda:0: the host was in a launch call with all earlier work finished in median 0% of the step's samples, counted within no queued work (an upper bound: a launch can start its work before it returns).
cuda:0: timing bias (no-queued share of the faster samples minus the slower, by sampler delay) median +13 points over 16 steps, range +4 to +36; measured, not a gate.
NVML: 5 of 16 samples in the series bins overlapping the window were not shown to be this job's alone (another process on the GPU, or its owner unread).
Python outside training (sampled, 5,554 samples in 125 judged steps): nothing at 1% of step time or more.
```

Key lines:

- "Bottleneck: waiting for data (step thread CPU-busy), 87% of step time; ... no queued GPU work for a
  median 87% of the step": the headline.
- "1. Each step waits 87% of its time for DataLoader 1 (no workers) ... the step thread was running or
  ready to run 100% of the time": CPU work in the loader, not I/O. DataLoader 1 is accelerate's
  `DataLoaderShard`; with no workers, `collate_fn`, and so the tokenizer, runs inside its `__next__`.
- "of the samples with no queued work, the step thread was observed ... in the DataLoader 100%".
- "Python outside training ... nothing at 1% of step time or more": the time is inside the loader, so
  the tokenizer is not named.

### memsage perf report: rerun on main, 2026-12-06

`memsage perf` on the bug, one run, with MemSage built from memsage-core `main` at `9c3c953b3` (CUDA 12.8 toolkit) and run on 2026-12-06 on torch 2.9.1+cu128; perf stops it at its default limit. The same `dataloader` verdict, at 87% of step time, with no queued GPU work of this process for a median 87% of the step. The control was not run on this build. Key lines:

```text
Bottleneck: waiting for data (step thread CPU-busy), 87% of step time; in the pace window this process had no queued GPU work for a median 87% of the step on cuda:0.
195 steps of the optimizer source, 125 eligible over 60.3 s; stopped: 100 eligible steps over at least 60 s
Step time: 459–524 ms median (p90 459–524 ms) over 125 judged steps, without MemSage's own timed work (0.2% of step time); DataLoader wait 87%, CUDA sync and copy 11%, CUDA memory calls 0%, other 3%; GPU busy 15% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. Each step waits 87% of its time for DataLoader 1 (no workers); GPU busy 15% (mean of 60 samples) (a graphics process, such as a display server, also used the device; its rendering is in this share) during these steps' time range. At most 87% shorter steps. While the step waited, the step thread was running or ready to run 100% of the time. Change to try: use worker processes (num_workers > 0) (it has no workers).
cuda:0: in the pace window (steps 5-36), in 12 of 12 instrumented steps this process had no queued work on its streams for at least 20% of the step (median 87%, sampled).
```

### memsage perf report: both arms on main, 2026-12-06

MemSage built from memsage-core `main` at `089e4370` (it includes memsage-core#1146, which keeps perf's step source when the capture manifest is trimmed), run on 2026-12-06 on torch 2.9.1+cu128. `memsage perf -q`, 3 launches per arm; perf stops each launch at its default limit. Bug: `dataloader` in 3 of 3 (86%, 126 steps judged each). Fixed: no `dataloader` verdict in 3 of 3 (522-669 steps judged); the headline is "Bottleneck: GPU work". Key lines of launch #0 of each arm:

Bug:

```text
Bottleneck: waiting for data (step thread CPU-busy), 86% of step time; in the pace window this process had no queued GPU work for a median 87% of the step on cuda:0.
196 steps of the optimizer source, 126 eligible over 60.0 s; stopped: 100 eligible steps over at least 60 s
Step time: 459–524 ms median (p90 459–524 ms) over 126 judged steps, without MemSage's own timed work (0.2% of step time); DataLoader wait 86%, CUDA sync and copy 11%, CUDA memory calls 0%, other 3%; GPU busy 13% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. Each step waits 86% of its time for DataLoader 1 (no workers); GPU busy 13% (mean of 60 samples) (a graphics process, such as a display server, also used the device; its rendering is in this share) during these steps' time range. At most 86% shorter steps. While the step waited, the step thread was running or ready to run 100% of the time. Change to try: use worker processes (num_workers > 0) (it has no workers).
```

Fixed:

```text
Bottleneck: GPU work. In the pace window this process had work queued for a median 91% of the step on cuda:0, and no host cause reached its threshold.
741 steps of the optimizer source, 669 eligible over 60.1 s; stopped: 100 eligible steps over at least 60 s
Step time: 65.5–81.9 ms median (p90 131–164 ms) over 669 judged steps, without MemSage's own timed work (0.8% of step time); DataLoader wait 5%, CUDA sync and copy 78%, CUDA memory calls 0%, other 17%; GPU busy unavailable (other_process)
```

### How MemSage points to the problem

The report says the GPU sits idle while 87% of each step goes to fetching the next batch, and that the
step thread is busy on the CPU during that wait, so the cost is CPU work in the loader, not I/O. With
no workers, that work is the collator, which here only tokenizes text. Timing or profiling the
tokenizer call then shows `convert_tokens_to_ids` rebuilding the added-token dict per token, which is
what PR #46323 fixes. The report does not name the tokenizer, and its own advice, worker processes,
would hide the cost on idle cores (about 22 of 24 were idle) but not remove it.

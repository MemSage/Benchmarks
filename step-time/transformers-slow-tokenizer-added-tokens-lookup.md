# transformers: a slow tokenizer rebuilds its added-token map for every token it converts

[← step-time](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Training step time (memsage perf) |
| Application | transformers at `ad032352` (5.10.0.dev0, the fix's first parent); torch 2.9.1+cu128, accelerate 1.13.0, tokenizers 0.22.2 |
| Upstream report | [huggingface/transformers#46315](https://github.com/huggingface/transformers/issues/46315) (transformers 5.9.0, closed by the fix); introduced by [PR #40936](https://github.com/huggingface/transformers/pull/40936); fixed by [huggingface/transformers#46323](https://github.com/huggingface/transformers/pull/46323) (merged 2026-06-03 as `d3f05911`, first released in v5.11.0) |
| Fix / control | The same tree with `d3f05911`'s diff applied (one file, +7 -2) |
| MemSage status | Reported |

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

**Reported.** On the one bug launch, `memsage perf` gives a `dataloader` step-time verdict: each step
waits 87% of its time for the DataLoader, which has no workers, with the step thread busy on the CPU
the whole time it waits. These are memsage perf (step time) findings, not memory findings. Its advice,
worker processes, is not the upstream fix, which is in the tokenizer's lookup. The fixed arm was not
run under MemSage.

### How it was run

`memsage perf -q` on the workload, one bug launch, 2026-11-29; perf stopped it at its default limit (125
eligible steps when 60 s had passed). Report read with `memsage report --json`.

| | |
|---|---|
| MemSage | 1.0.0, MemSage build `3595f207` (a deep wheel with MemScope analysis) |
| Python | CPython 3.12.7 |
| PyTorch | 2.9.1+cu128 |
| Libraries | transformers `ad032352`; accelerate 1.13.0; tokenizers 0.22.2 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### What MemSage reported on the bug

Judged: 125 steps over 60.0 s. D (DataLoader wait) 86.5%, S (sync) 10.7%, A (CUDA memory calls) 0%,
other 2.8%. Pace: finding, 14 of 14 steps, median no queued GPU work 87%. The report's first lines:

```text
Bottleneck: waiting for data (step thread CPU-busy), 87% of step time; in the pace window this process had no queued GPU work for a median 87% of the step on cuda:0.

1. Each step waits 87% of its time for DataLoader 1 (no workers); GPU busy 14% (mean of 60 samples) (a graphics process, such as a display server, also used the device; its rendering is in this share) during these steps' time range. At most 87% shorter steps. While the step waited, the step thread was running or ready to run 100% of the time. Change to try: use worker processes (num_workers > 0) (it has no workers).
```

DataLoader 1 is accelerate's `DataLoaderShard` (127 `__next__` calls, 51.8 s of wait). With no
workers, `collate_fn` runs inside `__next__`, so the wait includes the tokenizer.

### How MemSage points to the problem

The report says the GPU sits idle while 87% of each step goes to fetching the next batch, and that the
step thread is busy on the CPU during that wait, so the cost is CPU work in the loader, not I/O. With
no workers, that work is the collator, which here only tokenizes text. Timing or profiling the
tokenizer call then shows `convert_tokens_to_ids` rebuilding the added-token dict per token, which is
what PR #46323 fixes. The report's own advice, worker processes, would hide the cost on idle cores
(about 22 of 24 were idle) but not remove it.

### Control

The fixed arm was not run under MemSage, so a false `dataloader` verdict on the control is not ruled
out here. Its loader share by the workload's own timer was 6% of the step, under perf's 10% threshold.

### What the report does and does not say

- It names the loader, the share of the step, and that the wait is CPU-bound with no workers. It does
  not name the tokenizer or the property inside `collate_fn` that takes the time; its Python-outside-
  training section lists nothing, since that time is inside the DataLoader's `__next__`.
- The advice names the loader's configuration, not the code. A run with workers was not measured.

### Verification record

| Arm | `memsage perf` launches | Outcome |
|---|---|---|
| bug | 1 | `dataloader` verdict |
| fixed | 0 | not run |

The workload under MemSage passed the same per-launch checks as the reproduction.

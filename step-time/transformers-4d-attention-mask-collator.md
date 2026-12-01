# transformers: Trainer with a tokenizer pads per-sample 4D attention masks through nested Python lists

[← step-time](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Training step time (memsage perf) |
| Application | transformers at `5206626c` (5.8.0.dev0, the fix's first parent); torch 2.9.1+cu128, accelerate 1.13.0, tokenizers 0.22.2 |
| Upstream report | [huggingface/transformers#32101](https://github.com/huggingface/transformers/issues/32101) (transformers 4.41.0); fixed by [huggingface/transformers#45852](https://github.com/huggingface/transformers/pull/45852), merged 2026-05-12 as [`909ece88`](https://github.com/huggingface/transformers/commit/909ece888ed4b55402dc8acbb9c13ddf8ff977b5), first released in v5.9.0 |
| Fix / control | The same tree with `909ece88`'s diff applied (one change) |
| MemSage status | Reported |

### Summary

With a tokenizer passed to `Trainer`, the default collator is `DataCollatorWithPadding`, which calls
`PreTrainedTokenizerBase.pad` on every batch. When each sample carries a 4D attention mask of shape
`(1, L, L)`, `pad` converts every value to a Python object and rebuilds the batch with
`torch.tensor(<nested list>)`: for `L = 1024` and batch 4, 4 x 1,048,576 Python floats per batch, on
the training thread. Here the median step was 621.7 ms against 120.5 ms with the fix (5.16x), and the
collator alone 515.7 ms against 7.6 ms (68x).

### Root cause

- `Trainer.__init__` picks `DataCollatorWithPadding(processing_class)` when `processing_class` is a
  tokenizer, else `default_data_collator`. The issue's observation, "take away the pretrained tokenizer
  or the 4D mask and it is fast", is this branch.
- `PreTrainedTokenizerBase.pad` converts every key with `to_py_obj` when the inputs are tensors ("we
  cast them as python objects and rebuild them afterwards"), pads each sample with `_pad`, and returns
  `BatchEncoding(batch_outputs, tensor_type="pt")`, which calls `torch.tensor` on the nested list.
  `_pad` cannot pad a rank > 1 per-sample mask, so for a 4D mask the round trip only costs
  O(batch x L^2) Python objects.
- The fix pops a per-sample `attention_mask` with `ndim > 1` before the padding loop and puts it back
  at the end with `torch.stack`.

### Reproduction

- `LlamaForCausalLM`, random init: hidden 768, 8 layers, 12 heads, intermediate 3072, vocab 10,
  `max_position_embeddings` 1024, fp32, Trainer's default AdamW. The model is larger than the issue's
  so that the fixed arm's step is long enough to be a control.
- Map-style dataset: `input_ids` and `labels` of length 1024 and a float32 additive causal mask of
  shape `(1, 1024, 1024)` per sample (the issue's is float64 zeros; the pad path is the same).
- `Trainer(processing_class=<facebook/opt-125m tokenizer>)`, batch 4, `dataloader_num_workers` 0,
  `OMP_NUM_THREADS=1` in both arms (the host was shared). 60 steps per launch, 3 launches per arm.
- Bug: `5206626c`. Control: plus the fix. The issue's 4.41.0 was not run.
- Hardware/runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.99.02, 24 CPUs, CPython 3.12.7.

### Measured impact

Without MemSage, 2026-11-22:

| Launch | Median step | Collator per step (share) | Collator alone |
|---|---:|---:|---:|
| bug #0 | 688.6 ms | 575.3 ms (83%) | 591.6 ms |
| bug #1 | 612.7 ms | 500.2 ms (82%) | 515.7 ms |
| bug #2 | 621.7 ms | 509.1 ms (82%) | 515.2 ms |
| fixed #0 | 120.9 ms | 2.5 ms (2%) | 7.7 ms |
| fixed #1 | 120.5 ms | 2.1 ms (2%) | 7.6 ms |
| fixed #2 | 120.4 ms | 1.9 ms (2%) | 7.6 ms |

Median step 621.7 to 120.5 ms (5.16x). The PR measured the collator alone at 3650.73 to 11.80 ms per
batch at batch 32, the same mechanism at 8x the batch.

### Limitations

- One GPU, one host, one batch shape (4 x 1024).
- With the issue's model size, the fixed arm's residual loader wait is 11% of a 31 ms step.
- The issue streams samples from a `datasets.IterableDataset`; the case uses a map-style dataset of
  tensors. Both reach `pad()` with per-sample tensors.
- `OMP_NUM_THREADS=1` in both arms; with default threads on a loaded host the fixed collator was about
  10x slower.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage perf` gives a `dataloader` step-time verdict on every bug launch: each step
waits 82% of its time for the DataLoader, which has no workers. On every fixed launch it gives no
verdict. These are memsage perf (step time) findings, not memory findings. Its advice, worker
processes, is not the upstream fix, which is in the collator.

### How it was run

`memsage perf -q` on the workload, 3 launches per arm, 2026-11-22; `memsage perf` stops the program at
its default limit of 100 eligible steps spanning at least 60 s. Reports read with `memsage report
--json`.

| | |
|---|---|
| MemSage | 1.0.0, MemSage build `495fd287`, with MemScope analysis and the deep provider |
| Python | CPython 3.12.7 |
| PyTorch | 2.9.1+cu128 |
| Libraries | transformers `5206626c` (bug) / plus `909ece88`'s diff (fixed); accelerate 1.13.0; tokenizers 0.22.2 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### What MemSage reported on the bug

D = DataLoader wait, S = sync, O = other, as shares of step time.

| Launch | Judged steps (span) | D | S | O | Verdict | Pace |
|---|---|---:|---:|---:|---|---|
| bug #0 | 100 (62.5 s) | 82.3% | 15.4% | 2.2% | `dataloader`, DataLoader 1 | finding, median no queued work 83% |
| bug #1 | 100 (61.4 s) | 82.0% | 15.7% | 2.3% | `dataloader` | finding, 83% |
| bug #2 | 100 (64.9 s) | 82.9% | 14.6% | 2.5% | `dataloader` | finding, 83% |

The report's line on the bug:

```text
1. Each step waits 82% of its time for DataLoader 1 (no workers); GPU busy unavailable (process_unverified) during these steps' time range. At most 82% shorter steps. Change to try: use worker processes (num_workers > 0) (it has no workers).
```

CUDA memory calls were 0% everywhere. DataLoader 1 is the loader accelerate's `DataLoaderShard`
builds and iterates; Trainer's own loader (index 0) is never iterated. With no workers, `collate_fn`
runs inside the loader's `__next__`, so the wait includes the collator.

### How MemSage points to the problem

The report says that 82% of every step is spent waiting for the DataLoader, which has no workers, and that the GPU had no queued work for most of the step. Because a no-worker loader runs `collate_fn` inside its `__next__`, this points the user at the collator Trainer chose. Timing or profiling that collator shows `pad()` rebuilding the `(1, 1024, 1024)` masks through Python lists, which is what the upstream fix removes; the report's own advice, worker processes, would only move that work elsewhere.

### Control

| Launch | Judged steps (span) | D | S | O | Verdict |
|---|---|---:|---:|---:|---|
| fixed #0 | 494 (60.0 s) | 2.8% | 86.3% | 10.9% | none |
| fixed #1 | 490 (60.1 s) | 3.6% | 81.6% | 14.8% | none |
| fixed #2 | 491 (60.1 s) | 3.4% | 83.1% | 13.4% | none |

In the fixed arm S is the step thread waiting for the GPU at `trainer.py:1742`
(`torch.isnan(tr_loss_step)`); S carries no verdict.

### What the report does and does not say

- It names the loader that waits, the share of the step and that it has no workers. It does not name
  the code inside `collate_fn` (`pad()`'s Python-list round trip) that takes the time.
- Its advice, "use worker processes", would move the 500-575 ms per batch to other processes but still
  spend it; the upstream fix removes it. A run with workers was not measured.
- GPU busy was unavailable (`process_unverified`) in all six launches, because a display server shares
  the GPU, so the GPU-bound context could not be shown.
- In a pilot with the issue's smaller model, the fixed arm's residual loader wait was 11% of a 31 ms
  step; perf did not judge it because its own callback overhead was over 1%. Judged, it could have
  given the fixed arm a `dataloader` verdict too; the larger model was chosen for that reason.

### Verification record

| Arm | `memsage perf` launches | Outcome |
|---|---|---|
| bug | 3 | `dataloader` verdict 3/3 |
| fixed | 3 | no verdict 3/3 |

The workload under MemSage passed the same per-launch checks as the reproduction.

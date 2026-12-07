# transformers: Trainer with a tokenizer pads per-sample 4D attention masks through nested Python lists

[← performance](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Performance (memsage perf) |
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

**Reported.** `memsage perf` gives a `dataloader` performance verdict on every bug launch: each step
waits 82-83% of its time for the DataLoader, which has no workers. These are memsage perf (step time)
findings, not memory findings. Its advice, worker processes, is not the upstream fix, which is in the
collator.

### How it was run

`memsage perf -q` on the workload, 3 bug launches, 2026-11-22; `memsage
perf` stops the program at its default limit of 100 eligible steps spanning at least 60 s. DataLoader
wait 82.0%, 82.5% and 82.4% of step time, a `dataloader` verdict in each, median no queued GPU work
82-83%. The earlier run of the same day on an earlier build (DataLoader wait 82.0-82.9%, `dataloader`
verdict 3/3) gave the same verdict; its reports were not kept.

| | |
|---|---|
| MemSage | with MemScope analysis and the deep provider |
| Python | CPython 3.12.7 |
| PyTorch | 2.9.1+cu128 |
| Libraries | transformers `5206626c`; accelerate 1.13.0; tokenizers 0.22.2 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

Not run for this case.

### memsage preflight report

Not run for this case.

### memsage perf report

2026-11-22, `memsage perf -q` on the bug arm, launch #0. The full rendered
report:

```text
138 steps of the optimizer source, 100 eligible over 60.7 s; stopped: 100 eligible steps over at least 60 s
Step time: 524–655 ms median (p90 524–655 ms) over 100 judged steps, without MemSage's own timed work (0.2% of step time); DataLoader wait 82%, CUDA sync and copy 16%, CUDA memory calls 0%, other 2%; GPU busy 22% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. Each step waits 82% of its time for DataLoader 1 (no workers); GPU busy 22% (mean of 60 samples) (a graphics process, such as a display server, also used the device; its rendering is in this share) during these steps' time range. At most 82% shorter steps. Change to try: use worker processes (num_workers > 0) (it has no workers).
CUDA sync and copy: 16% of step time; calls per step: cudaStreamSynchronize 5, cudaMemcpyAsync 5; longest sites: transformers/trainer.py:1742 (Trainer._run_epoch) cudaStreamSynchronize 9.29 s, transformers/tokenization_utils_base.py:785 (BatchEncoding.to) cudaStreamSynchronize 326 ms; coverage: imports_patched; build Torch 2.9.1+cu128 (CUDA 12.8) not verified
CUDA memory calls: 0% of step time; 0 allocator retries and 0 segment releases in 100 judged steps
MemSage's own timed work, taken out of the steps: 0.19% of step time (at most 5%; 113 ms: optimizer_step_post 94.3 ms, operation_entry 7.26 ms, dataloader_next 5.11 ms, …); estimated work left in them: 0.03% (at most 1%; CUDA hooks 1.43 ms, allocator tracing (estimated) 15.4 ms, pace callback 2.41 ms); a share can read up to 0.2% of itself high where that work overlapped time the host had spare; hook work on other threads: 30.6 µs
Per optimizer step on this rank: 1 batch of 4 rows (4 rows), 1 backward call (all 100 judged steps).
GPU queue (pace window, 16 instrumented steps), cuda:0: this process had no queued work median 82% (step thread in memory calls 0%, DataLoader 100%, sync 0%), queued incl. markers 18%; instrumented steps -0.4% against plain
cuda:0: in the pace window (steps 5-36), in 14 of 14 instrumented steps this process had no queued work on its streams for at least 20% of the step (median 82%, sampled).
cuda:0: of the samples with no queued work, the step thread was observed in CUDA memory calls 0% (see Allocator stalls), in the DataLoader 100% (see DataLoader wait), in CUDA sync and copy 0% (see CUDA sync and copy), inside operators 0%, elsewhere 0%.
cuda:0: the host was in a launch call with all earlier work finished in median 0% of the step's samples, counted within no queued work (an upper bound: a launch can start its work before it returns).
cuda:0: timing bias (no-queued share of the faster samples minus the slower, by sampler delay) median +12 points over 16 steps, range -4 to +25; measured, not a gate.
NVML: all 21 samples in the series bins overlapping the window were this job's alone.
```

Key lines:

- "DataLoader wait 82%, CUDA sync and copy 16%, CUDA memory calls 0%, other 2%": the step is mostly
  waiting for data.
- "1. Each step waits 82% of its time for DataLoader 1 (no workers) ... Change to try: use worker
  processes (num_workers > 0)": the verdict. DataLoader 1 is the loader accelerate's `DataLoaderShard`
  builds and iterates; with no workers, `collate_fn` runs inside its `__next__`, so the wait includes
  the collator.
- "of the samples with no queued work, the step thread was observed ... in the DataLoader 100%": the GPU
  idles while the collator runs.

### memsage perf report: rerun on main, 2026-12-06

`memsage perf` on the bug, one run, with MemSage built from memsage-core `main` at `9c3c953b3` (CUDA 12.8 toolkit) and run on 2026-12-06 on torch 2.9.1+cu128; perf stops it at its default limit. The same `dataloader` verdict, at 82% of step time, with no queued GPU work of this process for a median 83% of the step. The control was not run on this build. Key lines:

```text
Bottleneck: waiting for data (step thread CPU-busy), 82% of step time; in the pace window this process had no queued GPU work for a median 83% of the step on cuda:0.
170 steps of the optimizer source, 100 eligible over 62.1 s; stopped: 100 eligible steps over at least 60 s
Step time: 524–655 ms median (p90 524–655 ms) over 100 judged steps, without MemSage's own timed work (0.2% of step time); DataLoader wait 82%, CUDA sync and copy 15%, CUDA memory calls 0%, other 2%; GPU busy 18% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. Each step waits 82% of its time for DataLoader 1 (no workers); GPU busy 18% (mean of 62 samples) (a graphics process, such as a display server, also used the device; its rendering is in this share) during these steps' time range. At most 82% shorter steps. While the step waited, the step thread was running or ready to run 100% of the time. Change to try: use worker processes (num_workers > 0) (it has no workers).
cuda:0: in the pace window (steps 5-36), in 14 of 14 instrumented steps this process had no queued work on its streams for at least 20% of the step (median 83%, sampled).
```

### How MemSage points to the problem

The report says that 82% of every step is spent waiting for the DataLoader, which has no workers, and that the GPU had no queued work for most of the step. Because a no-worker loader runs `collate_fn` inside its `__next__`, this points the user at the collator Trainer chose. Timing or profiling that collator shows `pad()` rebuilding the `(1, 1024, 1024)` masks through Python lists, which is what the upstream fix removes. The report does not name the code inside `collate_fn`, and its own advice, worker processes, would only move that work elsewhere.

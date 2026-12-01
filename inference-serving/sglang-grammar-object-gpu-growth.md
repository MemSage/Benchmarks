# SGLang: grammar-guided requests keep batch results in reference cycles

[← inference-serving](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Inference servers |
| Application | SGLang 0.5.4.post1, PyTorch 2.8.0 (cu128), xgrammar, flashinfer 0.5.3 |
| Upstream report | [sgl-project/sglang#19410](https://github.com/sgl-project/sglang/issues/19410) (closed by a bot as inactive); proposed fix [PR #19412](https://github.com/sgl-project/sglang/pull/19412) closed unmerged |
| Fix / control | [PR #20697](https://github.com/sgl-project/sglang/pull/20697) (merged 2026-03-23 as `999bad5a`, first in v0.5.10rc0; it fixes [#20640](https://github.com/sgl-project/sglang/issues/20640) and does not mention #19410), applied to 0.5.4.post1; also its single cycle-cutting line alone |
| MemSage status | Reported |

### Summary

With overlap scheduling, every grammar-guided batch in SGLang 0.5.4.post1
leaves its batch result in a reference cycle. Cycles that survive into the
oldest GC generation wait for a full collection, and none ran between requests
100 and 1,000. GPU memory grows by about 0.36 to 0.38 MiB per grammar-guided
request (321.5 and 345.6 MiB over 900 requests) and is flat for plain
requests. PR #20697 (0.2 and 0.3 MiB) and its one line that cuts the cycle
(0.3 MiB) stop it; the issue's own PR #19412 does not.

### Root cause

In `tp_worker.py`, overlap scheduling stores a closure in
`batch_result.delay_sample_func`, and the closure refers to `batch_result`: one
reference cycle per grammar batch. What the cycles hold is mostly
`ForwardBatch.out_cache_loc` (370 and 389 MiB at the end of the two bug runs),
the batch's KV slots: a view into the pool's whole free-slot tensor (about 3.6 MB
here, allocated at `allocator.py:164 TokenToKVPoolAllocator.free`), so a few
bytes of indices keep the whole tensor. Logits are about 8 MiB and
`vocab_mask` 5 MiB.

PR #20697's line `batch_result.delay_sample_func = None` breaks the cycle and
alone is enough. Its other two lines alone were not (270 MiB with only
`next_token_logits` cleared, 231 MiB with only `vocab_mask` cleared, vs 295 MiB
unpatched, one 750-request triage launch each).

Is this #19410's bug? Same version and request shape grow here and the fix for
#20640 stops it; that the reporter's growth had this cause is inferred. The
reporter saw 6-10 MiB per request on four L20Y GPUs with `--tp 4`; since each
held tensor is as long as the pool's free list, the rate should scale with the
KV pool (inferred: 0.8 MiB/request at `--mem-fraction-static 0.4` in triage).

### Reproduction

- Each launch: a fresh server, Qwen2.5-0.5B-Instruct, `--mem-fraction-static
  0.2`, xgrammar, one GPU; 1,000 sequential requests with the issue's prompt and
  `structural_tag`, 30 tokens each.
- Measure: the scheduler's `torch.cuda.memory_allocated()` from request 100 to
  1,000, then one `gc.collect()` and a count of self-cycles.
- Arms: bug; PR #20697; plain (unconstrained) requests on the bug; the single
  cycle-cutting line; PR #19412's final diff. Two launches per arm.
- Differences from the report: smaller model, one GPU, torch 2.8.0 instead of
  2.6.0, flashinfer 0.5.3 (the pinned 0.4.1 needs a build dependency no longer
  on PyPI).
- Hardware: one RTX PRO 4500 Blackwell (32 GB).

### Measured impact

Recorded 2026-11-23, without MemSage; all 10 launches as expected, no request
errors.

| Arm | Growth, requests 100 to 1,000 | Self-cycles at the end | Freed by one `gc.collect()` |
|---|---|---|---|
| Bug | 321.5, 345.6 MiB | 266, 283 | 386.8, 406.2 MiB |
| PR #20697 | 0.2, 0.3 MiB | 0 | 0.0 |
| Plain requests | 0.3, -0.3 MiB | 0 | 0.0 |
| Cycle-cut line only | 0.3, 0.3 MiB | 0 | 0.0 |
| PR #19412 | 373.7, 358.9 MiB | 287, 284 | 440.9, 415.5 MiB |

### Limitations

- The growth is bounded by the next full collection; no out-of-memory was provoked.
- Only `structural_tag` requests were recorded, not `json_schema` or `regex`.
- The reporter's four-GPU setup was not run.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` reports `POTENTIAL LEAK` of GPU
memory at `allocator.py:164` and names the holder: the closure
`TpModelWorker.forward_batch_generation.sample_batch_func` (via
`forward_batch.out_cache_loc`), and shows that one garbage collection frees
613.5 MiB, which points at the reference cycle. `memsage run` reports
`PERSISTENT GROWTH` at `allocator.py:164 TokenToKVPoolAllocator.free`: the
memory's allocation site, not the cycle. On an earlier build, `memsage run
--torch` reported no sustained growth on the PR #20697 control.

### How it was run

Both modes wrapped the real `python -m sglang.launch_server` with the case's
flags and grammar-guided (`structural_tag`) requests; buggy program only.

- `memsage preflight --torch --seconds 420`: 2026-11-29, MemSage build `3869a5e0`, 420 requests.
- `memsage run`: 2026-11-27, MemSage build `0c1c08c7`, 2,000 requests, 0 errors (not rerun on `3869a5e0`).

| | |
|---|---|
| MemSage build | `3869a5e0` (preflight), `0c1c08c7` (run), `f6c62773` (run on bug and control) |
| Python | 3.12.8 |
| PyTorch | 2.8.0+cu128 |
| SGLang | 0.5.4.post1 |
| Model | Qwen2.5-0.5B-Instruct, one GPU |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### What MemSage reported on the bug

`memsage preflight --torch` (`3869a5e0`, 2026-11-29):

- `POTENTIAL LEAK` (GPU) at `allocator.py:164`.
- Holder: the closure `TpModelWorker.forward_batch_generation.sample_batch_func`
  (via `forward_batch.out_cache_loc`), 106.9 MiB, reaching 31 of 32 inspected blocks.
- One collection freed 613.5 MiB, 585.9 MiB of it allocated at `allocator.py:164`.
- `0c1c08c7` (2026-11-27) gave the same holder: 103.4 MiB, reaching 30 of 32
  inspected of 159 surviving blocks (53 containers share this name); one
  collection freed 409.8 MiB (7,899.3 to 7,489.5 MiB allocated), 302.5 MiB of
  it from `allocator.py:164`.

`memsage run` (`0c1c08c7`, 2026-11-27): `PERSISTENT GROWTH`, 4.7 MiB/s over
windows 3-11 (R² 1.00), at `allocator.py:164 TokenToKVPoolAllocator.free`,
510.3 MiB in 158 blocks. That line allocates the free-slot tensor that
`out_cache_loc` is a view of.

### How MemSage points to the problem

A user sees GPU growth at `allocator.py:164 TokenToKVPoolAllocator.free` held by the closure `TpModelWorker.forward_batch_generation.sample_batch_func` (via `forward_batch.out_cache_loc`), and that one garbage collection frees most of it. Memory that a collection frees, held by a closure, points to a reference cycle through that closure: the delayed-sampling function stored on the batch result. That leads to the fix of clearing `batch_result.delay_sample_func` after use, the one line of PR #20697 that alone stops the growth.

### Control

- Not run under MemSage on `3869a5e0` or `0c1c08c7`.
- On MemSage build `f6c62773` (2026-11-23), `memsage run --torch`, one launch
  per arm: the PR #20697 control gave `NO SUSTAINED GROWTH` ("No sustained CUDA
  growth over 25 time windows"). On that build the bug itself was only
  `GROWTH RESOLVED` (a finding opened at window 11 and withdrawn at window 12,
  no site or holder), and the control's host leak check listed one
  "potential" suspect (a Tensor, holder unconfirmed) that was not investigated.

### What the report does and does not say

- preflight names the closure that forms the cycle and shows that a
  collection frees the memory: enough to point at the delayed-sampling closure.
- The holder is a name that 53 containers share, read from the inspected
  blocks, not a watched path to every block; it points at the cycle rather
  than proving it holds all of the growth.
- `run` names only the allocation line, not the cycle.
- On earlier builds MemSage's own allocator snapshot ran a full collection
  mid-run, which ended the growth and led to `GROWTH RESOLVED`.

### Verification record

| Date | MemSage build | Mode | Launches | Outcome |
|---|---|---|---:|---|
| 2026-11-29 | `3869a5e0` | `preflight --torch` | 1 (bug) | `POTENTIAL LEAK`, holder `sample_batch_func` closure |
| 2026-11-27 | `0c1c08c7` | `preflight --torch` | 1 (bug) | same holder |
| 2026-11-27 | `0c1c08c7` | `run` | 1 (bug) | `PERSISTENT GROWTH` at `allocator.py:164` |
| 2026-11-23 | `f6c62773` | `run --torch` | 1 bug, 1 control | bug `GROWTH RESOLVED`; control `NO SUSTAINED GROWTH` |

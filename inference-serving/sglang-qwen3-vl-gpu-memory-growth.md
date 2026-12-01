# SGLang: Qwen3-VL image requests keep finished requests' `pixel_values` on the GPU until CUDA OOM

[← inference-serving](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Inference servers |
| Application | SGLang 0.5.5.post3 (the docker tag named in the upstream thread), PyTorch 2.8.0 (cu128), sgl-kernel 0.3.17.post1, flashinfer 0.5.2, transformers 4.57.1, xgrammar 0.1.25 |
| Upstream report | [sgl-project/sglang#13940](https://github.com/sgl-project/sglang/issues/13940) (closed by the bot on 2026-02-02 without a root cause for TP=1) |
| Fix / control | [PR #17324](https://github.com/sgl-project/sglang/pull/17324) "Delete mm.feature after decode phase" (merged 2026-02-25 as `c0fdfd4`, first in v0.5.10rc0; not linked from the issue), backported as one hunk to 0.5.5.post3. Also tested: forcing `gc.collect()` every second, and the thread's CUDA IPC mitigation [PR #14123](https://github.com/sgl-project/sglang/pull/14123) |
| MemSage status | Reported |

### Summary

With Qwen3-VL image requests at TP=1, SGLang 0.5.5.post3 moves each image's
`pixel_values` to the GPU and never clears it. Finished requests are only
reachable from reference cycles, so their GPU tensors stay allocated until
Python's cyclic GC happens to collect them. After one wave of 96 image
requests about 3.1 GiB stays allocated in the scheduler, and the next wave hits
CUDA OOM (2 of 2 runs). With the PR #17324 backport, or with `gc.collect()`
every second, all 6 waves finish and the retained memory is 0.1 to 0.7 GiB.

### Root cause

`ScheduleBatch.prepare_for_extend` (`managers/schedule_batch.py`, line 1413 in
0.5.5.post3) does

```python
mm_item.feature = pixel_values.to(self.device, non_blocking=True)
```

and nothing clears `mm_item.feature` when the request finishes. The finished
`Req` and its `MultimodalInputs` are only reachable from reference cycles, so
the GPU tensors live until a cyclic GC collection old enough to include them.
One wave of large images is about 2.8 GiB of fp32 `pixel_values`; it survives
into the next wave, whose vision-encoder activations then exceed the 30%
headroom left by `--mem-fraction-static 0.7`. PR #17324 sets
`mm_item.feature = None` when a request finishes decoding; its description gives
the same cause (GC is not timely). Which cycle keeps the `Req` alive was not
identified.

### Reproduction

- Model: `Qwen/Qwen3-VL-2B-Instruct` in bf16 (not the reported 8B-FP8, so it
  fits a 32 GB GPU), TP=1, `--mem-fraction-static 0.7`. Weights take 4.3 GB and
  the KV pool fills the rest of the static fraction, leaving 8.7 GB for
  activations: the same headroom regime as the report.
- Images: 256 generated JPEGs (smooth random content, sides 256 to 2048 px,
  seed 0) instead of Unsplash Lite, giving 64 to 4,096 image tokens.
- Load: 6 waves x 96 requests, 64 client threads, 6 s idle between waves (the
  report sent 1,000 images in one stream). Requests follow the reporter's
  shape: system prompt, one image, JSON-schema `response_format`,
  `temperature=0`; `max_completion_tokens` 128 instead of 512.
- Measurement: per-process PyTorch caching-allocator counters once per second
  and `nvidia-smi` every 0.5 s; retained = scheduler allocated bytes at an idle
  point minus its idle-0 value.
- Variants: bug; PR #17324 backport; bug with `gc.collect()` every second; CUDA
  IPC transport without and with PR #14123.
- The TP>1 + CUDA IPC recycling failure that PR #14123 addresses needs two GPUs
  and was not reproduced.
- Hardware: one RTX PRO 4500 Blackwell (32 GB, 31.46 GiB usable), driver CUDA 13.4.

### Measured impact

Recorded 2026-11-11, without MemSage. MiB, settled at the end of the idle after
each wave.

| Variant | Waves completed | Scheduler retained after wave 0 | Max retained over waves | Peak scheduler (nvidia-smi) |
|---|---|---:|---:|---:|
| Bug, round 1 | 1 of 6, OOM in wave 1 (68 of 96 failed) | 3,108 | n/a | 30,882 |
| Bug, round 2 | 1 of 6, OOM in wave 1 (68 of 96 failed) | 3,095 | n/a | 30,668 |
| PR #17324 backport | 6 of 6, 0 errors | 258 | 690 | 29,094 |
| `gc.collect()` every 1 s | 6 of 6, 0 errors | 233 | 241 | 28,836 |
| CUDA IPC, pre-#14123 | 1 of 6, OOM in wave 1 (76 failed) | 3,073 | n/a | 28,870 |
| CUDA IPC + #14123 | 1 of 6, OOM in wave 1 (96 failed) | 3,498 | n/a | 28,494 |

The fp32 `pixel_values` of wave 0's 96 images, computed with the model's
`smart_resize`, total 2,791 MiB; the bug run retains 3,095 MiB. The OOM is
raised in the vision tower during a chunked prefill with "28.53 GiB is
allocated by PyTorch, 476.96 MiB is reserved but unallocated": live tensors,
not fragmentation.

### Limitations

- Only TP=1; the IPC rows show only that #14123 does not prevent the TP=1 OOM.
- The control is a one-hunk backport of #17324 to 0.5.5.post3, not v0.5.10.
- 2 bug runs and 1 run of each control, all with the same image set and seed.
  The OOM depends on one wave's `pixel_values` plus the next wave's activations
  exceeding about 8.7 GB.
- The reference cycle that holds the finished `Req` was not identified.

## Part 2: MemSage report

### Verdict

**Reported.** Both modes name the leaking line on the buggy program.
`memsage preflight --torch` reports `POTENTIAL LEAK` with `PERSISTENT GROWTH`
of the scheduler's CUDA memory at `schedule_batch.py:1413
ScheduleBatch.prepare_for_extend`, the line that moves `pixel_values` to the
GPU (5,862.2 MiB not freed on MemSage build `3869a5e0`). `memsage run` reports
`PERSISTENT GROWTH` at the same line (3,587.6 MiB in 117 blocks) and records
the CUDA OOM. Neither names the holder (the reference cycle). No control was
run under MemSage.

### How it was run

Both modes wrapped the SGLang server launch. MemSage needs about 100 s of load
for a growth verdict, so the MemSage runs used smaller waves than the case's
own (24 waves x 24 requests, 24 concurrent, 3 s idle) instead of 6 x 96.

- `memsage preflight --torch`: 2026-11-29, MemSage build `3869a5e0`, under a 420 s limit, until the server's CUDA OOM.
- `memsage run`: 2026-11-27, MemSage build `0c1c08c7` (not rerun on `3869a5e0`).

| | |
|---|---|
| MemSage build | `3869a5e0` (preflight), `0c1c08c7` (run) |
| Python | 3.12 |
| PyTorch | 2.8.0+cu128 |
| SGLang | 0.5.5.post3 |
| Model | Qwen3-VL-2B-Instruct (bf16), TP=1 |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### What MemSage reported on the bug

`memsage preflight --torch` (`3869a5e0`, 2026-11-29): each wave sends 24
requests; all 24 failed in every wave from wave 10 on (the server's CUDA OOM).

- `POTENTIAL LEAK`; the scheduler's report reads `PERSISTENT GROWTH` at
  `schedule_batch.py:1413`, 34.3 MiB/s, 5,862.2 MiB not freed.
- The capture was not finalized, so no holder pass ran and no holder is named.
- On `0c1c08c7` (2026-11-27) the same mode gave the same verdict: growth of the
  CUDA allocation floor 35.3 MiB/s over 20 s windows 17-25 (R² 1.00), 3,638.8
  MiB not freed, top site `schedule_batch.py:1413
  ScheduleBatch.prepare_for_extend`, 3,477.8 MiB in 120 blocks; the next sites,
  `logits_processor.py:900` (95.7 MiB) and `qwen3_vl.py:460` (48.3 MiB), are
  much smaller.

`memsage run` (`0c1c08c7`, 2026-11-27): `PERSISTENT GROWTH` in the scheduler,
CUDA allocation floor +35.8 MiB/s over windows 4-12 (R² 0.81), at
`schedule_batch.py:1413 ScheduleBatch.prepare_for_extend`, 3,587.6 MiB in 117
blocks. The OOM (wave 14) is recorded: a 36.0 MiB request with 32.5 MiB free
and 29,216.7 MiB live. 1,189 records were lost to a full native buffer.

### How MemSage points to the problem

A user sees a `POTENTIAL LEAK` with `PERSISTENT GROWTH` of the scheduler's CUDA memory and one dominant site, `schedule_batch.py:1413 ScheduleBatch.prepare_for_extend`, with several GiB not freed and far ahead of any other site. That line is `mm_item.feature = pixel_values.to(self.device, non_blocking=True)`, so the report says directly that per-request image tensors copied to the GPU are never released. From there the fix is to drop `mm_item.feature` when the request finishes, which is what PR #17324 does. `run` adds that the run ended in a CUDA OOM, linking the growth to the crash the user saw.

### Control

Not run under MemSage. Whether MemSage stays quiet on the PR #17324 backport
is not known.

### What the report does and does not say

- It names the exact allocation line of the retained tensors, which is the
  line PR #17324's fix targets.
- It does not name what keeps the finished requests alive (a reference cycle);
  in preflight the capture ended with the OOM, so the holder pass did not run.
- Small native host growths in the scheduler (xgrammar, cuDNN; a few MiB) were
  listed and not assessed; they are not this bug.
- At the case's own settings (6 waves x 96), an earlier build (`e833a7a8`,
  2026-11-24) gave no GPU verdict: the run ends too soon for a growth verdict.

### Verification record

| Date | MemSage build | Mode | Launches | Outcome |
|---|---|---|---:|---|
| 2026-11-29 | `3869a5e0` | `preflight --torch` | 1 | `PERSISTENT GROWTH` at `schedule_batch.py:1413` |
| 2026-11-27 | `0c1c08c7` | `preflight --torch` | 1 | same line, 3,477.8 MiB in 120 blocks |
| 2026-11-27 | `0c1c08c7` | `run` | 1 | same line, 3,587.6 MiB in 117 blocks, OOM recorded |
| 2026-11-24 | `e833a7a8` | `run`, case's own waves | 1 | no GPU verdict |

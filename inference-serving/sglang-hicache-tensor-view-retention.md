# SGLang: HiCache nodes keep small tensor views of large host storage

[← inference-serving](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Inference servers |
| Application | SGLang 0.5.9 (HiCache with the `file` L3 storage backend), PyTorch 2.9.1+cu128, sgl-kernel 0.3.21, flashinfer 0.6.3 |
| Upstream report | [sgl-project/sglang#19332](https://github.com/sgl-project/sglang/issues/19332) (SGLang 0.5.5 to 0.5.9), fixed |
| Fix / control | [PR #21624](https://github.com/sgl-project/sglang/pull/21624) "[HiCache] fix: Clone host indices to avoid memory leak" (merge commit `9cb362f7`, 2026-04-02); its `hiradix_cache.py` hunk applied to 0.5.9 |
| MemSage status | Reported |

### Summary

With `--enable-hierarchical-cache` and an L3 storage backend, each long-lived
HiCache host node stores a small view of the host allocator's free-slot tensor,
and that view keeps the whole (up to 10.4 MB) storage alive. In one bounded
multi-turn workload of 2,048 requests, the scheduler's RSS grew 3.58 GiB with
the bug and 0.41 GiB with PR #21624. The 2,080 host nodes hold only 4.5 MiB of
index views, but those views keep 411 distinct storages totalling 3.05 GiB
alive, 693x their own size. The reporter saw about 10 GB/h, over 200 GB, and
an OOM kill.

### Root cause

In `mem_cache/memory_pool_host.py` (0.5.9), `HostKVCache.free_slots` is an
int64 tensor with one entry per host token (1,302,144 tokens = 10.4 MB here).
`alloc(n)` returns `free_slots[:n]`, a view, and `free(idx)` rebuilds it:

```python
self.free_slots = torch.cat([self.free_slots, indices])   # memory_pool_host.py:270
```

`HiRadixCache.write_backup` stores the `alloc()` view as `node.host_value`, so
every long-lived node pins the whole `free_slots` storage that existed when it
was allocated. With an L3 backend almost every request goes through
`prefetch_from_storage`, which allocates host indices and frees the unused part,
so `free_slots` is re-created constantly and each new generation of nodes pins a
different ~10 MB storage for 2 KiB (256 tokens x 8 B) of its own data. The fix
stores `host_indices.clone()` in the node.

### Reproduction

- Model `Qwen/Qwen2.5-0.5B-Instruct` (the PR author's model family; the reporter
  used Qwen3-4B).
- The reporter's/PR's HiCache flags (`--page-size 128`, `kernel` I/O backend,
  `page_first` layout, `file` storage backend, `best_effort` prefetch), scaled
  down: `--hicache-size 16`, `--mem-fraction-static 0.12`, `--context-length
  16384`, `--disable-cuda-graph`.
- Workload: random token-id prompts, `max_new_tokens=1`, 64 conversations x 32
  turns, each turn appending 256 tokens to a 1,024-token prefix: 2,048
  requests, 10.7M prompt tokens, about 30 s of load, then a 20 s drain.
- The L3 file store was on tmpfs (not counted in the scheduler RSS).
- Measured: scheduler RSS every second, and a read-only walk of the radix tree
  every 5 s summing view bytes and distinct backing storages.
- Arms: bug (0.5.9) and fixed (0.5.9 + the PR hunk).
- Hardware: one RTX PRO 4500 Blackwell (32 GB), Python 3.12.14.

### Measured impact

Recorded 2026-11-11, without MemSage. Both arms: 2,048 requests, 0 errors.

| Arm | Scheduler RSS idle | After load + drain | Growth | Host nodes | View bytes | Storages kept | Their bytes | Kept / view |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bug | 17.25 GiB | 20.83 GiB | +3.58 GiB | 2,080 | 4.5 MiB | 411 | 3.05 GiB | 693 |
| PR #21624 | 17.25 GiB | 17.66 GiB | +0.41 GiB | 2,080 | 4.5 MiB | 2,080 | 4.5 MiB | 1.0 |

The retained storages account for 85% of the bug arm's growth and 96% of its
excess over the fixed arm. Memory does not come back after the load stops.
Earlier repetitions gave +3.52 / +3.49 GiB (bug) vs +0.58 / +0.56 GiB (fixed).
In the later MemSage launches of the bug the scheduler grew +3.01 to +7.76
GiB; why it varies was not checked.

### Limitations

- Bounded run with no host eviction: retention is capped by live nodes x the
  `free_slots` size. The issue's multi-hour, 200 GB curve was not reproduced.
- No no-L3 control was run; that L3 is needed comes from the issue and the code path.
- The fix control is the PR hunk on 0.5.9, not an upstream release; Mooncake
  backend not tested.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight` reports `POTENTIAL LEAK` at the leaking line,
`memory_pool_host.py:270 (free)` (the `torch.cat` that rebuilds `free_slots`),
3,357.0 MiB grown in the scheduler, with the HiCache callers that free host
indices. `memsage run` on an earlier build named the same function as its
first suspect (3,314.8 MiB not freed). Neither names the holder (the radix
nodes' `host_value` views). No control was run under MemSage.

### How it was run

Both modes wrapped the server launch of the case's bug arm (its own load,
2,048 requests); buggy program only. The case's driver stops the server at
the end, so the preflight launch recorded no end.

- `memsage preflight`: 2026-11-29, MemSage build `3869a5e0`.
- `memsage run`: 2026-11-24, MemSage build `d4180002` (not run on main).

| | |
|---|---|
| MemSage build | `3869a5e0` (preflight), `d4180002` (run) |
| Python | 3.12 |
| PyTorch | 2.9.1+cu128 |
| SGLang | 0.5.9 |
| Model | Qwen2.5-0.5B-Instruct |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### What MemSage reported on the bug

`memsage preflight` (`3869a5e0`, 2026-11-29):

- `POTENTIAL LEAK` at `memory_pool_host.py:270 (free)`, 3,357.0 MiB grown over
  58.9 s, called from `hiradix_cache.py:494 (_drain_release)` and `:1092
  (check_prefetch_progress)`.
- The launch recorded no end, so preflight's checks may not have run.
- On `0c1c08c7` (2026-11-27): the same site, 3,923.1 MiB over 68.6 s before
  77.8 s idle, 6,436.4 MiB live in 888 allocations at its highest point, the
  same callers, with the same note. Its holder line read "not searched (run
  again with `--native-holders`)", which was not tried.

An earlier development build (`b92e7a78`, 2026-11-25) rendered it as:

```text
Potential leak at srt/mem_cache/memory_pool_host.py:270 (free): grew 4894.0 MiB over 86.055 s, before 75.982 s idle (pid 1001791)
```

`memsage run` (`d4180002`, 2026-11-24, scheduler +7.25 GiB): first suspect
`HostKVCache.free (memory_pool_host.py:270)`, 3,314.8 MiB not freed in the
scheduler's 30 s window (398 samples). The second suspect,
`PreTrainedTokenizerFast.get_vocab` (7.9 MiB), is start-up memory.

### How MemSage points to the problem

A user sees a `POTENTIAL LEAK` of several GiB of host memory in the scheduler at `memory_pool_host.py:270 (free)`, the `torch.cat` that rebuilds `free_slots`, called from HiCache's prefetch release path (`_drain_release`, `check_prefetch_progress`). Memory allocated by a free-list rebuild should be short-lived, so its growth tells the user that something keeps old `free_slots` tensors alive. Following who keeps references into `free_slots` leads to `write_backup` storing `alloc()` views in the nodes, and to the fix of storing a `.clone()` (PR #21624). The report does not name the holder, so this last step is the user's.

### Control

Not run under MemSage. Whether MemSage stays quiet on the PR #21624 arm is not known.

### What the report does and does not say

- It names the allocation line and the callers on the prefetch/release path,
  which is where the storages are created.
- It does not say why they survive: the holder (radix nodes keeping
  `free_slots[:n]` views) is not named, and "kept by a small view" is not
  stated. The fix (`clone()` in `write_backup`) is in another file.
- Because the driver ends the server before preflight finishes, the report is
  read from the captures as left.
- On build `e833a7a8` (2026-11-24), `memsage run` did not name the line in 3
  launches (the scheduler's growth window was still open when the server was
  killed), and an earlier preflight build gave no section for the scheduler.

### Verification record

| Date | MemSage build | Mode | Launches | Outcome |
|---|---|---|---:|---|
| 2026-11-29 | `3869a5e0` | `preflight` | 1 (bug) | `POTENTIAL LEAK` at `memory_pool_host.py:270`, 3,357.0 MiB |
| 2026-11-27 | `0c1c08c7` | `preflight` | 1 (bug) | same site, 3,923.1 MiB |
| 2026-11-24 | `d4180002` | `run` | 1 (bug) | first suspect `HostKVCache.free`, 3,314.8 MiB |
| 2026-11-24 | `e833a7a8` | `run` | 3 (bug) | not named |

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
indices. `memsage run` on an earlier build named the same function,
`HostKVCache.free (memory_pool_host.py:270)`, as its first suspect (about
3,314.8 MiB not freed). Neither names the holder (the radix nodes'
`host_value` views).

### How it was run

Both modes wrapped the server launch of the case's bug arm (its own load,
2,048 requests); buggy program only. The case's driver stops the server at the
end: the `run` report reads `KILLED`, and the preflight launch recorded no end.

- `memsage run`: 2026-11-24, MemSage build `d4180002` (not run on main); the scheduler grew +7.25 GiB.
- `memsage preflight` (no `--torch`): 2026-11-29, MemSage build `3869a5e0`.

| | |
|---|---|
| MemSage build | `d4180002` (run), `3869a5e0` (preflight) |
| Python | 3.12 |
| PyTorch | 2.9.1+cu128 |
| SGLang | 0.5.9 |
| Model | Qwen2.5-0.5B-Instruct |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### memsage run report

`memsage run` on build `d4180002`, 2026-11-24; the `memsage report` rendering of
the capture, in full. The scheduler is pid 657335.

```text
memsage · run · overhead not measured   collector 39.2 ms CPU/s, peak RSS 58.9 MiB
────────────────────────────────────────────────────────────────────────────
KILLED  no OOM kill counted in cgroup:/user.slice/user-1001.slice/session-369.scope during the last binding
The target was killed by SIGKILL

CPU MEMORY
  host peak       32,111.0 MiB      highest sampled cgroup usage across the run (every process in it); latest cgroup
                                    /user.slice/user-1001.slice/session-369.scope, now 4,504.3 MiB; no cgroup limit
                                    recorded

WINDOWS
  windows         6 opened          1 deferred
  results         7 retained        0 evicted
  window 1        host_high_water   sites ok
  window 2        host_high_water   sites ok
  window 3        host_high_water   sites ok
  window 4        host_growth       holders ok, sites ok
  window 5        host_growth       sites ok
  window 6        host_growth       sites ok
  window 6 site 1 0.012 MiB         Socket._deserialize
                                    (zmq/
                                    sugar/socket.py:840) <- Socket.recv_pyobj
                                    (zmq/
                                    sugar/socket.py:1034)
  window 6 site 2 0.0037 MiB        by_kind (memsage/engine/callbacks.py:65) <-
                                    costs
                                    (memsage/engine/_bootstrap/_memsage_engine.py:991)
  window 6 site 3 0.0014 MiB        __create_fn__.<locals>.__init__ (<string>:32) <-
                                    DetokenizerManager.handle_batch_token_id_out
                                    (sglang/
                                    srt/managers/detokenizer_manager.py:369)
  window 6 site 4 0.001 MiB         _loader_status
                                    (memsage/engine/_bootstrap/_memsage_engine.py:914) <- costs
                                    (memsage/engine/_bootstrap/_memsage_engine.py:995)
  window 6 site 5 0.00073 MiB       _memsage_engine_join.<locals>.health
                                    (memsage/engine/_bootstrap/_memsage_bootstrap.py:256) <- Thread.run
                                    (
                                    threading.py:1012)

BIG ALLOCATIONS
  threshold       16.0 MiB          12 native processes reported
  pid 657213      peak 0 MiB        file; nothing surviving at exit; 0 finished
  pid 657270      peak 0 MiB        nvidia-smi; nothing surviving at exit; 0 finished
  pid 657430      peak 0 MiB        file; nothing surviving at exit; 0 finished
  pid 657434      peak 0 MiB        file; nothing surviving at exit; 0 finished
  pid 657579      peak 0 MiB        nvidia-smi; nothing surviving at exit; 0 finished
  pid 657621      peak 0 MiB        ninja; nothing surviving at exit; 0 finished
  pid 657787      peak 0 MiB        triton/
                                    backends/nvi…; nothing surviving at exit; 0 finished
  pid 657789      peak 0 MiB        triton/
                                    backends/nvi…; nothing surviving at exit; 0 finished
  pid 657822      peak 0 MiB        ninja; nothing surviving at exit; 0 finished
  pid 657836      peak 0 MiB        ninja; nothing surviving at exit; 0 finished
  pid 657838      peak 0 MiB        ninja; nothing surviving at exit; 0 finished
  pid 658378      peak 0 MiB        ninja; nothing surviving at exit; 0 finished

PROCESSES
  root            pid 657046        killed by signal 9
  joined          5 processes       5 lost
  forks           at least 24 not captured
                                    forked children of joined processes, which are not observed
  unconnected     24 processes      descendants that never joined (forked children, non-Python processes), sampled from
                                    /proc; peak RSS together 10,107.4 MiB

PROCESS  python (pid 657335)
UNAVAILABLE  evidence missing; evidence covers an observed prefix through step unavailable
No CUDA growth record in this artifact

GPU MEMORY
  allocator peak  4,676.0 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   4,786.0 MiB       allocator-reserved bytes, whole run; not added to allocated

NEXT
  → inspect the host and process detail
    memsage report --verbose <output>
    machine-readable: memsage report --json <output>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  ⚠  POTENTIAL MEMORY LEAK DETECTED (2 suspects)                    ║
║     Evidence: potential leak at HostKVCache.free (sglang/srt/mem_  ║
║               cache/memory_pool_host.py:270) (allocated without  ║
║               the GIL, sampled)                                    ║
╚════════════════════════════════════════════════════════════════════╝
  Scope         : windows record joined processes; 24 forked processes not
                  checked, anonymous growth up to 0.0 MiB
Suspect #1  [GROWING SITE]  HostKVCache.free (sglang/srt/mem_cache/memory_pool_host.py:270) (allocated without the GIL, sampled)
  Evidence      : potential leak at HostKVCache.free (sglang/srt/mem_cache/memory_pool_host.py:270) (allocated without the GIL,
                  sampled); in 1 growth window
  Window 4      : about 3314.8 MiB not freed of about 3466.6 MiB allocated,
                  estimated from 398 samples; 99% of its first-half bytes kept
                  (cut: deadline) (7,193,348 allocations not recorded; a library
                  was loaded)
  Native stack  : c10::alloc_cpum in libc10.so <-
                  c10::DefaultCPUAllocator::allocatem in libc10.so <- c10::Stora
                  geImpl::StorageImpl(c10::StorageImpl::use_byte_size_t,
                  c10::SymInt const&, c10::Allocator*, bool) in libtorch_cpu.so
                  <- at::TensorBase
                  at::detail::_empty_generic<long>(c10::ArrayRef<long>,
                  c10::Allocator*, c10::DispatchKeySet, c10::ScalarType,
                  std::optional<c10::MemoryFormat>) in libtorch_cpu.so (398 of
                  398 unwound samples)
Suspect #2  [GROWING SITE]  PreTrainedTokenizerFast.get_vocab (transformers/tokenization_utils_fast.py:248)
  Evidence      : potential leak at PreTrainedTokenizerFast.get_vocab (transformers/tokenization_utils_fast.py:248); in 1 growth
                  window
  Window 3      : 7.9 MiB not freed of 20.4 MiB allocated; retention not
                  measured (cut: deadline)
  Native stack  : pyo3::conversions::std::num::<impl
                  pyo3::conversion::IntoPyObject for u32>::into_pyobject in
                  tokenizers.abi3.so <- pyo3::conversions::std::map::<impl
                  pyo3::conversion::IntoPyObject for
                  std::collections::hash::map::HashMap<K,V,H>>::into_pyobject in
                  tokenizers.abi3.so <-
                  tokenizers::tokenizer::PyTokenizer::__pymethod_get_vocab__ in
                  tokenizers.abi3.so <- pyo3::impl_::trampoline::trampoline in
                  tokenizers.abi3.so (15 of 33 unwound samples)
  Native stack  : pyo3::conversions::std::string::<impl
                  pyo3::conversion::IntoPyObject for
                  alloc::string::String>::into_pyobject in tokenizers.abi3.so <-
                  pyo3::conversions::std::map::<impl
                  pyo3::conversion::IntoPyObject for
                  std::collections::hash::map::HashMap<K,V,H>>::into_pyobject in
                  tokenizers.abi3.so <-
                  tokenizers::tokenizer::PyTokenizer::__pymethod_get_vocab__ in
                  tokenizers.abi3.so <- pyo3::impl_::trampoline::trampoline in
                  tokenizers.abi3.so (13 of 33 unwound samples)
  Native stack  : pyo3::conversions::std::string::<impl
                  pyo3::conversion::IntoPyObject for
                  alloc::string::String>::into_pyobject in tokenizers.abi3.so <-
                  pyo3::conversions::std::map::<impl
                  pyo3::conversion::IntoPyObject for
                  std::collections::hash::map::HashMap<K,V,H>>::into_pyobject in
                  tokenizers.abi3.so <-
                  tokenizers::tokenizer::PyTokenizer::__pymethod_get_vocab__ in
                  tokenizers.abi3.so <- pyo3::impl_::trampoline::trampoline in
                  tokenizers.abi3.so (5 of 33 unwound samples)
Status: POTENTIAL MEMORY LEAK DETECTED (2 suspects)
```

Key lines:

- `Suspect #1  [GROWING SITE]  HostKVCache.free (sglang/srt/mem_cache/memory_pool_host.py:270)`: the line that rebuilds `free_slots` with `torch.cat`.
- `Window 4      : about 3314.8 MiB not freed of about 3466.6 MiB allocated ... 99% of its first-half bytes kept`: almost nothing allocated there is freed.
- `Native stack  : c10::alloc_cpu ... _empty_generic`: the bytes are CPU tensor storage.
- Suspect #2, `PreTrainedTokenizerFast.get_vocab` (7.9 MiB), is start-up memory, not this bug.

### memsage preflight report

`memsage preflight` on build `3869a5e0`, 2026-11-29; the `memsage report`
rendering of the output. Kept: the headline, the process table and the
scheduler's native-growth section. Cut: the holder analyses of the other
processes (Python start-up objects such as file-lock registries).

```text
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
memsage: preflight did not finish <output>: its captures were read as they were left
preflight: POTENTIAL LEAK
  Potential leak at srt/mem_cache/memory_pool_host.py:270 (free): grew 3357.0 MiB over 58.926 s, before 112.575 s idle (pid 526333)
  The launch recorded no end: the target did not start, is still running, or its launcher was stopped before it finished, so the checks may not have run.

captured processes: incomplete
       pid     ppid kind         peak    at exit  state  command
    526787        - -       100.0 KiB   51.1 KiB  unrecorded  
    526793        - -       100.0 KiB   51.1 KiB  unrecorded  
    526669        - -         2.1 MiB  338.3 KiB  unrecorded  
         -        - -        68.2 MiB   25.5 MiB  unrecorded  
    526333        - -        23.0 GiB   23.0 GiB  unrecorded  
    526680        - -       100.0 KiB   51.1 KiB  unrecorded  
    526727        - -       100.0 KiB   51.1 KiB  unrecorded  
    526692        - -        99.9 KiB   51.1 KiB  unrecorded  
    526797        - -       100.0 KiB   51.1 KiB  unrecorded  
    526711        - -       100.0 KiB   51.1 KiB  unrecorded  
    526774        - -       100.0 KiB   51.1 KiB  unrecorded  
    526694        - -       100.0 KiB   51.1 KiB  unrecorded  
    526744        - -       100.0 KiB   51.1 KiB  unrecorded  
    526666        - -         9.5 MiB  344.0 KiB  unrecorded  
    526334        - -        68.2 MiB   24.5 MiB  unrecorded  
    526766        - -       100.0 KiB   51.1 KiB  unrecorded  
    526751        - -       100.0 KiB   51.1 KiB  unrecorded  
    526739        - -       100.0 KiB   51.1 KiB  unrecorded  
    526662        - -         9.5 MiB  348.6 KiB  unrecorded  
    526718        - -       100.0 KiB   51.1 KiB  unrecorded  
    526710        - -       100.0 KiB   51.1 KiB  unrecorded  
    526332        - -       114.6 KiB   54.3 KiB  unrecorded  
    526682        - -       100.0 KiB   51.1 KiB  unrecorded  
    526759        - -       100.0 KiB   51.1 KiB  unrecorded  
    526779        - -       100.0 KiB   51.1 KiB  unrecorded  
    526661        - -         2.1 MiB  333.4 KiB  unrecorded  
    526670        - -       100.0 KiB   51.5 KiB  unrecorded  
    526623        - -         6.6 MiB    4.6 MiB  unrecorded  
    526660        - -       102.0 KiB   52.9 KiB  unrecorded  
[...]

=== MemSage native memory growth (pid 526333) ===
(code locations whose live bytes rose steadily from one third of the
 capture to their highest point, or to the one before the process went
 idle, where the line says so; idle is making few allocations that
 last, so it may have been computing; the memory may still be in use)
Potential leak at srt/mem_cache/memory_pool_host.py:270 (free)
  grew 3357.0 MiB over 58.926 s, before 112.575 s idle; 6961.9 MiB live in 963 allocations at its highest point
  tensor data in CPU memory, by the Python line that allocated it
  called from: srt/mem_cache/memory_pool_host.py:57 (wrapper) < srt/mem_cache/hiradix_cache.py:494 (_drain_release)
  called from: srt/mem_cache/memory_pool_host.py:57 (wrapper) < srt/mem_cache/hiradix_cache.py:1092 (check_prefetch_progress)
  held by: not searched (run again with --native-holders to search for what holds it)

[...]
```

Key lines:

- `Potential leak at srt/mem_cache/memory_pool_host.py:270 (free): grew 3357.0 MiB over 58.926 s ... (pid 526333)`: pid 526333 is the scheduler (23.0 GiB peak in the process table).
- `called from: ... hiradix_cache.py:494 (_drain_release)` and `... hiradix_cache.py:1092 (check_prefetch_progress)`: HiCache's prefetch release path.
- `held by: not searched (run again with --native-holders ...)`: no holder is named.
- `The launch recorded no end ... so the checks may not have run`: the case's driver stopped the server.

### How MemSage points to the problem

A user sees a `POTENTIAL LEAK` of several GiB of host memory in the scheduler at `memory_pool_host.py:270 (free)`, the `torch.cat` that rebuilds `free_slots`, called from HiCache's prefetch release path (`_drain_release`, `check_prefetch_progress`); `memsage run` names the same function as its first suspect. Memory allocated by a free-list rebuild should be short-lived, so its growth tells the user that something keeps old `free_slots` tensors alive. Following who keeps references into `free_slots` leads to `write_backup` storing `alloc()` views in the nodes, and to the fix of storing a `.clone()` (PR #21624). The reports do not name the holder, so this last step is the user's.

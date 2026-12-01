# vLLM: `warning_once` keeps a live exception and pins the `LLM` instance

[← inference-serving](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Inference servers |
| Application | vLLM 0.27.1 (the version the bug was reported on), PyTorch 2.13.0+cu130 |
| Upstream report | [vllm-project/vllm#54096](https://github.com/vllm-project/vllm/issues/54096) (fixed) |
| Fix / control | [PR #54098](https://github.com/vllm-project/vllm/pull/54098) (merged 2026-09-15, `b6ce7143`; not in v0.29.0, in v0.30.0). The fixed control was not set up or run |
| MemSage status | Reported |

### Summary

vLLM's `warning_once` is an `lru_cache`, and a kernel-import fallback passes the
live `ImportError` to it as a format argument. The cache key keeps the
exception, its traceback, and every frame and local on the raising path; that
path runs inside `LLM.__init__`, so whenever the kernel import fails the `LLM`
under construction is pinned and `del llm` frees nothing. In the case's run the
`LLM` was still alive after `del llm` and `gc.collect()`, with 6,288,339,968
bytes (5.86 GiB) of CUDA memory still allocated. The upstream report saw it on
the AWS Neuron platform plugin; the reporter says it is platform-independent.

### Root cause

Several call sites pass the live exception into the cached logger, e.g.
`Platform.import_kernels`:

```python
logger.warning_once("Failed to import from vllm._C: %r", e)
```

`warning_once` is backed by `functools.lru_cache`, so the cache key keeps `e`
forever, and through `e.__traceback__` every frame on the raising path,
including `LLM.__init__`'s. The EngineCore then survives until interpreter
exit. The fix formats the exception eagerly at the five kernel-import sites.

That the cache is what keeps the `LLM` was confirmed by MemSage's own report
(below), not by an independent check: clearing the cache with
`_print_warning_once.cache_clear()` and checking that the `LLM` then dies was
not done.

### Reproduction

- Runtime: vLLM 0.27.1, torch 2.13.0+cu130, Python 3.12.
- Import shim: the bug needs the kernel import in `import_kernels` to fail. On
  CUDA, 0.27.1's `CudaPlatform.import_kernels` imports
  `vllm._C_stable_libtorch` and on failure calls `logger.warning_once("Failed to
  import from vllm._C_stable_libtorch: %r", e)`, the same pattern. That import
  succeeds on a CUDA build, so the case lets the extension load and then hides
  the module from later imports: its kernels stay registered, only
  `import_kernels`' import fails, and the rest is vLLM's own code. This stands
  in for the reporter's platform; it is a deviation from the report.
- Workload: one `LLM` (Qwen2.5-0.5B-Instruct, eager, in-process engine,
  `gpu_memory_utilization=0.2`), 4 prompts x 16 tokens, `del llm`,
  `gc.collect()`, then 20 s more. Only the first `LLM` of a process is pinned.
- The warning was logged three times (from `vllm/_custom_ops.py`,
  `vllm/kernels/vllm_c.py` and `vllm/kernels/aiter_ops.py`), each with its own
  `ImportError`: three of the cache's five entries.
- Hardware: one RTX PRO 4500 Blackwell (32 GB).

### Measured impact

Measured by the workload itself, in its runs under MemSage (2026-11-28 and
2026-11-29); no run without MemSage and no fixed control are recorded.

| | Bug (vLLM 0.27.1 + shim) |
|---|---|
| `LLM` alive after `del llm` and `gc.collect()` | yes |
| CUDA memory still allocated after `del` | 6,288,339,968 bytes (5.86 GiB) |
| `warning_once` cache entries | 5 (3 of them the `ImportError`s) |

### Limitations

- The case uses an import shim to make the kernel import fail; the reporter's
  Neuron platform was not run.
- The holder is confirmed by MemSage's report, not by an independent
  `cache_clear()` check.
- The fixed control (v0.30.0, or PR #54098 on 0.27.1 with the same shim) was
  not set up or run.
- The retention is one-time (one pinned `LLM` per process), not growth.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` gives a `WARN` from its B19 check
(memory kept only by a stored exception's traceback): 5,907.7 MiB of CUDA
tensor storage is kept only by 3 stored `ModuleNotFoundError`s through their
tracebacks' finished frames, and the `lru_cache` of
`vllm.logger._print_warning_once` keeps the exceptions. This is a check
warning, not a leak verdict. It is MemSage's account of the holder; the case
makes the import fail with a shim, and no independent `cache_clear()` check
was run.

### How it was run

`memsage preflight --torch` around the case's workload (one `LLM`, `del`,
`gc.collect()`, 20 s idle), buggy program only: 2026-11-29, MemSage build
`3869a5e0`, one launch. The workload printed the `LLM` alive after `del`, with
6,288,339,968 bytes of CUDA memory still allocated.

| | |
|---|---|
| MemSage build | `3869a5e0` |
| Python | 3.12 |
| PyTorch | 2.13.0+cu130 |
| vLLM | 0.27.1, with the import shim |
| Model | Qwen2.5-0.5B-Instruct, eager, in-process engine |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### memsage run report

Not run for this case.

### memsage preflight report

`memsage preflight --torch` on build `3869a5e0`, 2026-11-29; the
`memsage report` rendering of the output. Cut: the holder analyses of the three
helper processes (pids 564723, 564725, 564854: compiled regexes, CPU-feature
probes).

```text
preflight: WARN
  [warn] Memory kept only by a stored exception's traceback
      5,907.7 MiB (5,907.7 MiB CUDA tensor storage) is kept only by 3 stored `ModuleNotFoundError`s, through the traceback's finished frames, which will not run again:
  self (5,907.7 MiB)  WorkerWrapperBase.init_worker (worker_base.py:317); in vllm
  `lru_cache of vllm.logger._print_warning_once` keeps the exception
      -> Usually: keep the exception's text (`str(e)`, or the formatted message) instead of the exception, clear its traceback (`e.__traceback__ = None`, `traceback.clear_frames(e.__traceback__)`), or drop the stored exception when it is no longer needed. A program may keep an exception on purpose (a future, retry state); the memory is still kept only by frames that will not run again.
  Potential leak at vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so (torch::stable::new_empty(torch::stable::Tensor const&, c10::HeaderOnlyArrayRef<long>, std::optional<c10::ScalarType>,...): grew 571.0 KiB over 53.256 s (pid 564523)

memsage · torch preflight · snapshot · process-564523-e16adb037cd7 · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

IMPACT
  GPU growth      not judged        6 time windows watched (30 s) (too few windows)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      6,227.7 MiB       peak categories unavailable (no tracked peak on this device); the peak is the
                                    highest bytes at an analysed point on this device; devices are never summed
  cuda:0 outside the step
                  6,227.7 MiB       tracked requested bytes, not in the step peaks; setup 6,227.7 MiB

COVERAGE
  step changes need at least two analyzer snapshots
  allocation sites measured for 0 steps; of the 0 kept in the record: 0 covered, 0 partial from arming, 0 not covered; 0
  shown, 0 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <output> --verbose
    machine-readable: memsage report <output> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.

memsage · torch preflight · snapshot · process-564723-4d3147e0bafa · overhead not measured
────────────────────────────────────────────────────────────────────────────
UNAVAILABLE  no PyTorch GPU use seen
Nothing to capture on the GPU

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  No per-device GPU peak was recorded.

COVERAGE
  step changes unavailable (unavailable: segmented_spool_uncertified)
  allocation sites declined (cuda_not_initialized)

NEXT
  → inspect the capture's detail
    memsage report <output> --verbose
    machine-readable: memsage report <output> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.

memsage · torch preflight · snapshot · process-564725-a7ae303e7ae7 · overhead not measured
────────────────────────────────────────────────────────────────────────────
UNAVAILABLE  no PyTorch GPU use seen
Nothing to capture on the GPU

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  No per-device GPU peak was recorded.

COVERAGE
  step changes unavailable (unavailable: segmented_spool_uncertified)
  allocation sites declined (cuda_not_initialized)

NEXT
  → inspect the capture's detail
    memsage report <output> --verbose
    machine-readable: memsage report <output> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.

No PyTorch GPU use seen in 1 process that never imported torch (process-564854-48caf0b6da34): its section is in memsage report --verbose and --json.

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
    564523   564519 root      2.3 GiB    1.3 GiB  complete  <case>/...
    564723   564523 exec    142.9 KiB   18.2 KiB  complete  -c
    564725   564523 exec    223.9 KiB   40.6 KiB  complete  -c
    564854   564523 exec      5.6 MiB  246.0 KiB  complete  <case>/...
    564981   564854 fork    460.0 KiB  446.3 KiB  exited_without_close  <case>/...
c10 CPU and pinned allocations are also present in the host stream

analyses of pid 564523 (root):
=== MemSage holders ===
Coverage: partial
builtin_function_or_method  (30 of 30 proven, allocated at <frozen abc>:123 in __subclasscheck__)
  No root       : nothing the walk can read holds it; highest: set ->
                  weakref.ReferenceType -> builtin_function_or_method
  Holder        : weakref.ReferenceType -> set
weakref.ReferenceType  (29 of 29 proven, allocated at <frozen abc>:123 in __subclasscheck__)
  No root       : nothing the walk can read holds it; highest: set ->
                  weakref.ReferenceType
  Holder        : set
                : builtin_function_or_method -> weakref.ReferenceType
host-memory analyses of pid 564523 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention, holders; memsage report --verbose

=== MemSage native memory growth (pid 564523) ===
(code locations whose live bytes rose steadily from one third of the
 capture to their highest point; the memory may still be in use)
Potential leak at vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so (torch::stable::new_empty(torch::stable::Tensor const&, c10::HeaderOnlyArrayRef<long>, std::optional<c10::ScalarType>,...)
  grew 571.0 KiB over 53.256 s; 571.0 KiB live in 1,011 allocations at its highest point
  Python caller: vllm/vllm_flash_attn/flash_attn_interface.py:317 (flash_attn_varlen_func)
  called from: vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so (flash::mha_varlen_fwd(torch::stable::Tensor, torch::stable::Tensor const&, torch::stable::Tensor const&, std::optiona...) < vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so (torch::stable::detail::boxer_impl<std::vector<torch::stable::Tensor, std::allocator<torch::stable::Tensor> >, c10::gu...)
  held by: not searched (run again with --native-holders to search for what holds it)

[...]
```

Key lines:

- `preflight: WARN` / `[warn] Memory kept only by a stored exception's traceback`: the B19 check.
- ``5,907.7 MiB (5,907.7 MiB CUDA tensor storage) is kept only by 3 stored `ModuleNotFoundError`s, through the traceback's finished frames``: the memory `del llm` should have freed.
- `self (5,907.7 MiB)  WorkerWrapperBase.init_worker (worker_base.py:317)`: the frame local through which the model's tensors are reached.
- `` `lru_cache of vllm.logger._print_warning_once` keeps the exception ``: the logging cache is the root.
- The `Potential leak` at flash-attn `new_empty` (571.0 KiB) is unrelated.

### How MemSage points to the problem

A user sees a warning that 5,907.7 MiB of CUDA tensor storage is kept only by 3 stored `ModuleNotFoundError`s through their tracebacks' finished frames, and that the `lru_cache` of `vllm.logger._print_warning_once` keeps the exceptions. That tells them why `del llm` frees nothing: a logging cache holds exception objects, and their tracebacks hold the frames of model construction. The fix follows directly: do not pass live exceptions to `warning_once`, format them first, which is what PR #54098 does at the kernel-import sites.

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
makes the import fail with a shim, and no independent `cache_clear()` check or
fixed control was run.

### How it was run

`memsage preflight --torch` around the case's workload (one `LLM`, `del`,
`gc.collect()`, 20 s idle), buggy program only.

- 2026-11-29, MemSage build `3869a5e0`, one launch.
- 2026-11-28, a MemSage development build with the B19 check before it was
  merged, one launch (same result); and build `edc5043c` without B19.
- `memsage run` was not run.

| | |
|---|---|
| MemSage build | `3869a5e0` |
| Python | 3.12 |
| PyTorch | 2.13.0+cu130 |
| vLLM | 0.27.1, with the import shim |
| Model | Qwen2.5-0.5B-Instruct, eager, in-process engine |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### What MemSage reported on the bug

On `3869a5e0` (2026-11-29): `WARN` (B19), 5,907.7 MiB of CUDA tensor storage
kept only by 3 stored `ModuleNotFoundError`s through their tracebacks'
finished frames, `self` of `WorkerWrapperBase.init_worker`
(`worker_base.py:317`), the exceptions kept by the `lru_cache` of
`vllm.logger._print_warning_once`. The workload printed the `LLM` alive after
`del`, 6,288,339,968 bytes of CUDA memory still allocated. Also one unrelated
`POTENTIAL LEAK` (flash-attn `new_empty`, 571.0 KiB).

Rendered on the 2026-11-28 development build (an excerpt: two 0.0 MiB local
lines, the remedy line and the unrelated flash-attn finding are left out):

```text
preflight: WARN
  [warn] Memory kept only by a stored exception's traceback
      5,907.7 MiB (5,907.7 MiB CUDA tensor storage) is kept only by 3 stored `ModuleNotFoundError`s, through the traceback's finished frames, which will not run again:
  self (5,907.7 MiB)  WorkerWrapperBase.init_worker (worker_base.py:317); in vllm
  `lru_cache of vllm.logger._print_warning_once` keeps the exception
```

### How MemSage points to the problem

A user sees a warning that 5,907.7 MiB of CUDA tensor storage is kept only by 3 stored `ModuleNotFoundError`s through their tracebacks' finished frames, and that the `lru_cache` of `vllm.logger._print_warning_once` keeps the exceptions. That tells them why `del llm` frees nothing: a logging cache holds exception objects, and their tracebacks hold the frames of model construction. The fix follows directly: do not pass live exceptions to `warning_once`, format them first, which is what PR #54098 does at the kernel-import sites.

### Control

Not run. The fixed control (v0.30.0, or PR #54098 with the same shim) was not
set up, so whether B19 stays quiet on it is not checked.

### What the report does and does not say

- It names the full chain the upstream report describes: the `lru_cache` of
  `_print_warning_once` → the stored exceptions → their tracebacks' frames →
  the memory (through `self` of `init_worker`), with its size.
- It names `WorkerWrapperBase.init_worker`'s `self`, not the `LLM` object itself.
- The holder is MemSage's finding; it was not confirmed independently by
  clearing the cache. The import failure is induced by a shim.
- On build `edc5043c` (2026-11-28, without B19) `preflight --torch` did not
  report it: one surviving `LLM` is not growth, so the holder search does not
  examine it. Its two `POTENTIAL LEAK` findings (Triton `loadBinary` 4.1 MiB,
  flash-attn `new_empty` 571 KiB) were not this bug.

### Verification record

| Date | MemSage build | Mode | Launches | Outcome |
|---|---|---|---:|---|
| 2026-11-29 | `3869a5e0` | `preflight --torch` | 1 (bug) | `WARN` (B19), 5,907.7 MiB, held by `_print_warning_once`'s `lru_cache` |
| 2026-11-28 | development build with B19 | `preflight --torch` | 1 (bug) | same `WARN` |
| 2026-11-28 | `edc5043c` | `preflight --torch` | 1 (bug) | not reported |

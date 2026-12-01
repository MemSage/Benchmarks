# vLLM: PyTorch stable-ABI `str` unboxing leaks 48 B of host heap per op call

[← inference-serving](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Inference servers |
| Application | vLLM 0.27.1 (bug) vs 0.28.0 (fixed), both on PyTorch 2.13.0+cu130 |
| Upstream report | [vllm-project/vllm#50150](https://github.com/vllm-project/vllm/issues/50150) (fixed); PyTorch side [pytorch/pytorch#191340](https://github.com/pytorch/pytorch/issues/191340) |
| Fix / control | vLLM [PR #51185](https://github.com/vllm-project/vllm/pull/51185) (merge `f8d03e7`, 2026-08-09, in v0.28.0, not in v0.27.1), which ports [pytorch@7f0ec65](https://github.com/pytorch/pytorch/commit/7f0ec65bfab968887fc9f23bf319ba3413e1f36f) (lands in torch 2.14); low level: a minimal stable-ABI extension built with the stock vs the 7f0ec65 header |
| MemSage status | Reported |

### Summary

PyTorch 2.13's stable-ABI header heap-allocates a `std::string` for every
`str` argument of a custom op and never frees it. vLLM's
`reshape_and_cache_flash` takes a `str` and is dispatched once per attention
layer per step whenever it runs eagerly, so each call leaks one 48-byte heap
chunk. Measured as EngineCore live heap during eager decode: +48.97 B/call on
vLLM 0.27.1 (about 820 MiB/h at this call rate) vs 0.77 B/call on 0.28.0. A
CPU-only stable-ABI extension gives exactly 48.00 vs 0.00 B/call with the
stock vs patched header. The reporters saw about 0.5 GB/h of host growth.

### Root cause

`ToImpl<std::string>::call` in `torch/csrc/stable/stableivalue_conversions.h`:

```cpp
auto strptr = new std::string(data, length);
...
return *strptr;
```

It returns a copy and never deletes the heap object: one 32-byte `std::string`
(a 48-byte glibc chunk) per unboxing. The header is compiled into the
extension, so the leak lives in vLLM's `_C_stable_libtorch.abi3.so`, not in
libtorch. `reshape_and_cache_flash(..., str kv_cache_dtype, ...)` runs eagerly
in eager mode and in the attention split of piecewise compilation. 7f0ec65
builds the string on the stack; vLLM PR #51185 applies that hunk to a shadow
copy of the header when building against torch 2.13.x.

### Reproduction

- Low level (CPU only): a minimal extension with two no-op stable ops,
  `with_str(Tensor, str)` and `without_str(Tensor, int)`, built twice (stock and
  patched header); 2,000,000 calls each in a fresh process, measuring glibc
  live heap (`mallinfo2().uordblks`) and VmRSS.
- End to end: vLLM in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`, as in the
  reporter's environment, so the measuring process is the EngineCore),
  Qwen2.5-0.5B-Instruct, `enforce_eager=True`, `FLASH_ATTN` (FlashAttention 2);
  one warm-up, then 150 rounds of 8 prompts x 256 tokens; growth per call is the
  least-squares slope of heap against a call counter on `reshape_and_cache_flash`.
- Deviations: RTX PRO 4500 Blackwell instead of L40S; Qwen2.5-0.5B instead of
  the reporters' Voxtral/Whisper or Gemma-4-31B; vLLM 0.27.1 vs 0.28.0 on torch
  2.13.0 instead of the report's 0.26.0 / torch 2.11.0 (the vLLM fix only covers
  torch 2.13.x builds); about 3 minutes of decode per leg instead of hours; the
  default compiled mode was not tested.
- Python 3.12; one RTX PRO 4500 Blackwell (32 GB).

### Measured impact

Recorded 2026-11-11, without MemSage.

Low level (torch 2.13.0+cu130, 2,000,000 calls each):

| Header | Op | Live heap growth | B/call (heap) | B/call (RSS) |
|---|---|---:|---:|---:|
| stock | `without_str` | 0 B | 0.00 | 0.00 |
| stock | `with_str` | 96,000,000 B (91.55 MiB) | 48.00 | 48.00 |
| 7f0ec65 | `without_str` | 0 B | 0.00 | 0.00 |
| 7f0ec65 | `with_str` | 0 B | 0.00 | 0.00 |

End to end (915,456 `reshape_and_cache_flash` calls measured per leg):

| vLLM | Decode time | Live heap growth | Heap B/call | VmRSS growth | Heap MiB/h |
|---|---:|---:|---:|---:|---:|
| 0.27.1 (bug) | 187.1 s | +42.66 MiB | 48.97 | +0.00 MiB | 822 |
| 0.28.0 (fixed) | 178.6 s | +0.59 MiB | 0.77 | +1.48 MiB | 14 |

RSS stayed flat in the 3-minute window: the leaked chunks are first carved from
free, already-resident heap (about 1.45 GiB live heap and 3.7 GiB RSS at start);
RSS rises once that is used up, over hours.

### Limitations

- The end-to-end bug/fixed pair are different releases; other changes between
  them are not excluded by the run itself, though the header patch is the only
  change to `_C_stable_libtorch`'s `str` unboxing.
- The RSS phase of the leak (hours) was not run.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight` reports `POTENTIAL LEAK` at the leaking C++
function, `torch::stable::detail::ToImpl<std::string>::call` in vLLM's
`_C_stable_libtorch.abi3.so`, with the Python caller `reshape_and_cache_flash`
(3.3 MiB grown over 416 s on MemSage build `3869a5e0`). `memsage run` does not
report it. No control was run under MemSage.

### How it was run

Both modes ran the case's end-to-end workload on vLLM 0.27.1 (in-process
engine, eager decode); buggy program only.

- `memsage preflight` (30 rounds requested, default time limit): 2026-11-29, MemSage build `3869a5e0`.
- `memsage run` (150 rounds): 2026-11-27, MemSage build `0c1c08c7` (not rerun on `3869a5e0`).

| | |
|---|---|
| MemSage build | `3869a5e0` (preflight), `0c1c08c7` (run) |
| Python | 3.12 |
| PyTorch | 2.13.0+cu130 |
| vLLM | 0.27.1 |
| Model | Qwen2.5-0.5B-Instruct, `enforce_eager=True`, `FLASH_ATTN` |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### What MemSage reported on the bug

`memsage preflight` (`3869a5e0`, 2026-11-29):

- `POTENTIAL LEAK` at `vllm/_C_stable_libtorch.abi3.so
  (torch::stable::detail::ToImpl<std::string>::call)`, 3.3 MiB grown over
  416 s (4.6 MiB live at the end).
- Python caller: `reshape_and_cache_flash` (`_custom_ops.py:2624`).
- On `0c1c08c7` (2026-11-27): the same site, 2.2 MiB grown over 415.0 s, 2.7 MiB
  live in 87,851 allocations at its highest point (13 rounds, 73,728 calls
  after round 0).

`memsage run` (`0c1c08c7`, 2026-11-27): not reported. The workload's own
measurement under `run` was +49.94 B of EngineCore live heap per call over
915,456 calls. MemSage's two suspects were both `torch/nn/functional.py:2615
embedding` at start-up, not this leak.

### How MemSage points to the problem

A user sees a `POTENTIAL LEAK` in native code at `torch::stable::detail::ToImpl<std::string>::call` inside vLLM's `_C_stable_libtorch.abi3.so`, called from `reshape_and_cache_flash`. That names the stable-ABI conversion of a `str` argument as the leaking code, in a header compiled into vLLM's extension rather than in libtorch. Reading that function shows the `new std::string` that is never deleted, and the fix is to build the string on the stack (pytorch@7f0ec65, ported by vLLM PR #51185).

### Control

Not run under MemSage. Whether MemSage stays quiet on vLLM 0.28.0 is not known.

### What the report does and does not say

- preflight names the exact C++ function that leaks and the vLLM op that calls
  it; the 48-byte-per-call pattern and the header fix are not stated.
- The figures are small (a few MiB in about 7 minutes) because the leak is 48
  B per call beside a live heap of over 1 GiB.
- `run` misses it: the op's small allocations are sampled (one sample per 256
  KiB), too few in the first half of a window to show bytes kept; they are
  made with the GIL released and the entry has no native stack.
- On build `e833a7a8` (2026-11-24) neither mode reported it.

### Verification record

| Date | MemSage build | Mode | Launches | Outcome |
|---|---|---|---:|---|
| 2026-11-29 | `3869a5e0` | `preflight` | 1 (bug) | `POTENTIAL LEAK` at `ToImpl<std::string>::call`, 3.3 MiB |
| 2026-11-27 | `0c1c08c7` | `preflight` | 1 (bug) | same site, 2.2 MiB |
| 2026-11-27 | `0c1c08c7` | `run` | 1 (bug) | not reported |
| 2026-11-24 | `e833a7a8` | `run`, `preflight` | 1 each (bug) | not reported |

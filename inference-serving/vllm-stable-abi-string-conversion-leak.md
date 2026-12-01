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
`_C_stable_libtorch.abi3.so` (3.3 MiB grown over 416 s), and the capture's
growth record gives the Python caller `reshape_and_cache_flash`. `memsage run`
does not report it: its two suspects are start-up `embedding` allocations.

### How it was run

Both modes ran the case's end-to-end workload (`run_e2e.py`) on vLLM 0.27.1
(in-process engine, eager decode); buggy program only.

- `memsage run` (150 rounds): 2026-11-27, MemSage build `0c1c08c7`.
- `memsage preflight` (30 rounds requested; stopped by the default 600 s limit): 2026-11-29, MemSage build `3869a5e0`.

| | |
|---|---|
| MemSage build | `0c1c08c7` (run), `3869a5e0` (preflight) |
| Python | 3.12 |
| PyTorch | 2.13.0+cu130 |
| vLLM | 0.27.1 |
| Model | Qwen2.5-0.5B-Instruct, `enforce_eager=True`, `FLASH_ATTN` |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### memsage run report

`memsage run` on build `0c1c08c7`, 2026-11-27 (no `--torch` flag; MemSage
reported in its torch layout because the program uses PyTorch); the report
printed at exit, in full.

```text
memsage · torch · overhead not measured   collector 16.0 ms CPU/s, peak RSS 83.6 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)
No sustained CUDA growth over 43 time windows

CPU MEMORY
  host peak       3,133.3 MiB       highest resident memory of the training process
  /dev/shm        0 MiB             1 files this job maps or holds (1 unlinked, size unknown); mount 0% of 62,919.3 MiB
                                    used

GPU MEMORY
  allocator peak  7,847.2 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   7,920.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak     7,847.2 MiB       cuda:0 (GPU-…) allocated, whole run; reserved 7,920.0 MiB; lower bound
                                    (reset_race_possible)
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  7,831.1 MiB       tracked requested bytes, not in the step peaks; setup 7,831.1 MiB

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <output>
    machine-readable: memsage report --json <output>
    verify with a bounded diagnostic run (command template): memsage preflight --torch run_e2e.py <same arguments>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  ⚠  POTENTIAL MEMORY LEAK DETECTED (2 suspects)                    ║
║     Evidence: potential leak at embedding (torch/nn/functional.py  ║
║               :2615)                                               ║
╚════════════════════════════════════════════════════════════════════╝
  Scope         : windows record joined processes; 1 forked process not checked
Suspect #1  [GROWING SITE]  embedding (torch/nn/functional.py:2615)
  Evidence      : potential leak at embedding (torch/nn/functional.py:2615); in 1 growth window
  Window 1      : 77.6 MiB not freed of 77.6 MiB allocated; 100% of its
                  first-half bytes kept (cut: deadline) (a library was loaded)
Suspect #2  [GROWING SITE]  embedding (torch/nn/functional.py:2615) (allocated without the GIL, sampled)
  Evidence      : potential leak at embedding (torch/nn/functional.py:2615) (allocated without the
                  GIL, sampled); in 1 growth window
  Window 1      : about 69.6 MiB not freed of about 71.7 MiB allocated,
                  estimated from 264 samples; 99% of its first-half bytes kept
                  (cut: deadline) (a library was loaded)
Status: POTENTIAL MEMORY LEAK DETECTED (2 suspects)
```

Key lines:

- `NO SUSTAINED GROWTH ... over 43 time windows`: no GPU growth; the leak is on the host.
- `POTENTIAL MEMORY LEAK DETECTED (2 suspects)`: both are `embedding (torch/nn/functional.py:2615)` in window 1, `(a library was loaded)`: start-up memory, not this leak.
- Nothing names `ToImpl<std::string>::call` or `reshape_and_cache_flash`. The workload's own measurement under this run was +49.94 B of heap per call over 915,456 calls; the op's small allocations are sampled (one sample per 256 KiB) and were not judged growing.

### memsage preflight report

`memsage preflight` on build `3869a5e0`, 2026-11-29: everything MemSage printed
after the workload's lines.

```text
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
preflight: POTENTIAL LEAK
  Potential leak at site-packages/vllm/_C_stable_libtorch.abi3.so (torch::stable::detail::ToImpl<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > >::call...): grew 3.3 MiB over 416.389 s (pid 528616)
preflight advisory reports: <output>
capture: 1 + 4 processes, 2401.6 MiB peak (root), incomplete; stopped at the default 600 s limit; use --seconds N for longer
```

No `memsage report` rendering of this output was kept. The Python caller and
the live bytes are in the capture's native-growth record
(`native_growth.json`), trimmed to this site:

```json
{
 "kind": "native",
 "frame": {
  "file": "vllm/_C_stable_libtorch.abi3.so",
  "function": "torch::stable::detail::ToImpl<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > >::call(unsigned long, unsigned long, bool) [clone .isra.0]",
  "line": 0
 },
 "python_frame": {
  "file": "vllm/_custom_ops.py",
  "function": "reshape_and_cache_flash",
  "line": 2624
 },
 "growth_bytes": 3485920,
 "seconds": 416.389,
 "live_bytes_end": 4862528,
 "allocations": 151954
}
```

Key lines:

- `Potential leak at site-packages/vllm/_C_stable_libtorch.abi3.so (torch::stable::detail::ToImpl<std::__cxx11::basic_string<...> >::call...)`: the stable-ABI conversion of a `str` argument, compiled into vLLM's extension.
- `grew 3.3 MiB over 416.389 s (pid 528616)`: small because the leak is 48 B per call beside a live heap of over 1 GiB.
- `"python_frame"`: `vllm/_custom_ops.py`, `reshape_and_cache_flash`, line 2624: the op that passes the string.
- `"live_bytes_end": 4862528` (4.6 MiB) in 151,954 allocations.

### How MemSage points to the problem

A user sees a `POTENTIAL LEAK` in native code at `torch::stable::detail::ToImpl<std::string>::call` inside vLLM's `_C_stable_libtorch.abi3.so`, called from `reshape_and_cache_flash`. That names the stable-ABI conversion of a `str` argument as the leaking code, in a header compiled into vLLM's extension rather than in libtorch. Reading that function shows the `new std::string` that is never deleted, and the fix is to build the string on the stack (pytorch@7f0ec65, ported by vLLM PR #51185). `memsage run` would not have led there.

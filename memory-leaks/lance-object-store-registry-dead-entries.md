# Lance: `ObjectStoreRegistry` keeps a dead cache entry for every distinct storage-options key

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | Lance (pylance) at `03ba7e743` (15.0.0-beta.7), built from source with line tables; the last buggy release is pylance 14.0.2 |
| Upstream report | [lance-format/lance#5658](https://github.com/lance-format/lance/issues/5658); fixed |
| Fix / control | [PR #10385](https://github.com/lance-format/lance/pull/10385), squash-merged as `0dccc0fad` (2026-10-30); first fixed release pylance 15.0.0b13. The control is the same tree with the PR's diff applied |
| MemSage status | Reported |

### Summary

Lance's `ObjectStoreRegistry` caches `Weak<ObjectStore>` keyed by `(path, ObjectStoreParams)`, and the
key includes the storage options. Dead entries were removed only when the same key was looked up
again, so when almost every key is distinct (rotating credentials, vended credentials, a per-dataset
metrics label) they are never removed. Each keeps the path, a clone of the params with the storage
options, and the `Weak` allocation for the life of the `Session`. The memory is in a Rust `HashMap`
behind a Python API. In the reproduction the buggy build grew 9.544 KiB per dataset open (RSS
181 -> 554 MiB over 40,000 opens); the fixed build did not grow.

### Root cause

- `get_store` removed a dead entry only when the same key was looked up again.
- The bulk `retain` was in `active_stores()`, which opening a dataset never calls.

The fix sweeps dead entries before an insert once the cache has doubled relative to its live entries
(floor 64, configurable with `object_store_cache_prune_threshold`).

### Reproduction

- One `lance.Session`; one dataset opened 40,000 times, each with a distinct 4 KiB storage option (a
  rotated credential); `count_rows()`; drop. RSS sampled at nine points; KiB-per-open slope after the
  first eighth.
- Bug: Lance at `03ba7e743`. Control: the same tree plus PR #10385. Both built from source with debug
  line tables and not stripped, so native stacks resolve Lance's Rust frames.
- For `memsage run`, 60,000 opens paced to about 140 s; for `preflight`, 30,000 opens.
- Deviations: only the rotating-storage-options trigger; the namespace-table path is not exercised.
- Hardware and runtime: x86_64 Linux, CPython 3.13.15 (reproduction) and 3.13.18 (2026-11 MemSage
  runs), Rust 1.98.1.

### Measured impact

Without MemSage (2026-11-07):

| | Bug | Fixed |
|---|---|---|
| KiB per open (40,000 opens) | 9.544 | 0.0 |
| RSS, first -> last sample | 181 -> 554 MiB | 181 -> 182 MiB |

The leak per open depends on the workload (each open carries a 4 KiB option).

### Limitations

- One trigger, one host, one run per configuration.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --native-holders` reported a `POTENTIAL LEAK` in Lance's Rust code at
`src/object_store/storage_options.rs:359` (`with_static_options`), 175.6 MiB over 104 s, and at the
key strings, `conversions/std/string.rs:155`, 165.8 MiB, and traced what holds them to blocks
allocated in the object-store provider (`providers.rs:333`). `memsage run` reported
`POTENTIAL MEMORY LEAK DETECTED (1 suspect)`, the growing site `LanceDataset.__init__`
(`dataset.py:908`), the Python call that opens a dataset, with a native stack into
`with_storage_options`.

### How it was run

One run of the bug per mode, plain (host-memory) modes, on the case's workload: 60,000 dataset opens
with distinct 4,096-byte storage-option tokens, paced 2 ms apart.

| | `run --no-live` | `preflight --native-holders` |
|---|---|---|
| MemSage build | 2026-11-26 | 2026-11-27 |
| Python | CPython 3.13.18 | CPython 3.13.18 |
| Libraries | Lance at `03ba7e743`, built from source with line tables; pyarrow 26.0.1 | same |
| Hardware | x86_64 Linux, CPU workload | same |

In the `run` launch the workload could not write its own result file at the end (`FileNotFoundError`
on its output path), after the opens had finished, so the report opens with `TARGET FAILED`.

### memsage run report

`memsage run --no-live`, 2026-11-26, rendered afterwards with `memsage report`.

```text
memsage · run · overhead not measured   collector 9.5 ms CPU/s, peak RSS 44.2 MiB
────────────────────────────────────────────────────────────────────────────
TARGET FAILED
The target ended with exit status 1

CPU MEMORY
  host peak       779.0 MiB         highest sampled cgroup usage across the run (every process in it); latest cgroup
                                    /user.slice/user-1001.slice/user@1001.service/app.slice/
                                    run-r19bc076dcf824da78ba15c35a92b988c.scope, now 169.4 MiB; least headroom 40,790.6
                                    MiB at
                                    /user.slice/user-1001.slice/user@1001.service/app.slice/
                                    run-r19bc076dcf824da78ba15c35a92b988c.scope

WINDOWS
  windows         3 opened          2 deferred
  results         3 retained        0 evicted
  window 1        host_growth       sites ok
  window 2        host_growth       holders ok, sites ok
  window 3        host_growth       no result
  window 2 site 1 110.1 MiB         LanceDataset.__init__
                                    (
                                    runtime/variants/bug/lance/dataset.py:908) <- dataset
                                    (
                                    runtime/variants/bug/lance/__init__.py:303)
  window 2 site 2 1.8 MiB           LanceDataset.__init__
                                    (
                                    runtime/variants/bug/lance/dataset.py:908) <- dataset
                                    (
                                    runtime/variants/bug/lance/__init__.py:303) (estimated from samples)
  window 2 site 3 0.0017 MiB        _loader_status
                                    (memsage/engine/_bootstrap/
                                    _memsage_engine.py:912) <- costs
                                    (memsage/engine/_bootstrap/
                                    _memsage_engine.py:995)
  window 2 site 4 0.0014 MiB        _rss_bytes
                                    (memsage/engine/_bootstrap/
                                    _memsage_engine.py:920) <- costs
                                    (memsage/engine/_bootstrap/
                                    _memsage_engine.py:992)
  window 2 site 5 0.0014 MiB        _rss_bytes (memsage/engine/host_root.py:90) <-
                                    HostLayer.snapshot
                                    (memsage/engine/host_root.py:192)

PROCESSES
  root            pid 1917359       ended, exit 1
  joined          0 processes       no other Python process joined

NEXT
  → inspect the host and process detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  ⚠  POTENTIAL MEMORY LEAK DETECTED (1 suspect)                     ║
║     Evidence: potential leak at LanceDataset.__init__              ║
║               (lance/dataset.py:908)                               ║
╚════════════════════════════════════════════════════════════════════╝
Suspect #1  [GROWING SITE]  LanceDataset.__init__ (lance/dataset.py:908)
  Evidence      : potential leak at LanceDataset.__init__
                  (lance/dataset.py:908); in 2 growth windows
  Window 1      : 115.7 MiB not freed of 178.4 MiB allocated; 65% of what it
                  allocated is kept at every age (65% to 65%) (cut: deadline)
  Window 2      : 110.1 MiB not freed of 169.8 MiB allocated; 65% of what it
                  allocated is kept at every age (65% to 65%) (cut: deadline)
  Native stack  : <std::alloc::System as
                  core::alloc::global::GlobalAlloc>::alloc (/rustc/48a229ceaefd4
                  985c50990b14116b6d856af0985/library/std/src/sys/alloc/unix.rs:
                  14) in lance.abi3.so <- clone<alloc::string::String,
                  alloc::string::String, std::hash::random::RandomState,
                  alloc::alloc::Global> (/rustc/48a229ceaefd4985c50990b14116b6d8
                  56af0985/library/std/src/collections/hash/map.rs:1439) in
                  lance.abi3.so <- with_storage_options
                  (src/dataset/builder.rs:337) in lance.abi3.so <- new
                  (src/dataset.rs:1040) in lance.abi3.so (205 of 406 unwound
                  samples)
  Native stack  : <std::alloc::System as
                  core::alloc::global::GlobalAlloc>::alloc (/rustc/48a229ceaefd4
                  985c50990b14116b6d856af0985/library/std/src/sys/alloc/unix.rs:
                  14) in lance.abi3.so <- extract<alloc::string::String>
                  (pyo3-0.29.3/src/types/any.rs:1326) in lance.abi3.so <- extract<pyo3::types::any::PyAny,
                  std::collections::hash::map::HashMap<alloc::string::String,
                  alloc::string::String, std::hash::r
                  (pyo3-0.29.3/src/instance.rs:1012) in lance.abi3.so <-
                  {closure#0} (pyo3-0.29.3/src/impl_/trampoline.rs:91) in
                  lance.abi3.so (194 of 406 unwound samples)
  Native stack  : <std::alloc::System as
                  core::alloc::global::GlobalAlloc>::alloc (/rustc/48a229ceaefd4
                  985c50990b14116b6d856af0985/library/std/src/sys/alloc/unix.rs:
                  14) in lance.abi3.so <- with_capacity<alloc::alloc::Global>
                  (/rust/deps/hashbrown-0.17.1/src/raw.rs:1661) in lance.abi3.so
                  <- extract<pyo3::types::any::PyAny,
                  std::collections::hash::map::HashMap<alloc::string::String,
                  alloc::string::String, std::hash::r
                  (pyo3-0.29.3/src/instance.rs:1012) in lance.abi3.so <-
                  {closure#0} (pyo3-0.29.3/src/impl_/trampoline.rs:91) in
                  lance.abi3.so (7 of 406 unwound samples)
Status: POTENTIAL MEMORY LEAK DETECTED (1 suspect)
```

Key lines:

- `Suspect #1 [GROWING SITE] LanceDataset.__init__ (lance/dataset.py:908)`, `65% of what it
  allocated is kept at every age`: each dataset open leaves memory behind.
- `Native stack : ... clone<alloc::string::String, ...> ... <- with_storage_options
  (src/dataset/builder.rs:337) <- new (src/dataset.rs:1040)` (205 of 406 samples): the kept memory
  is a clone of the storage-options map, made while the dataset is built.

### memsage preflight report

`memsage preflight --native-holders`, 2026-11-27, rendered afterwards with
`memsage report`.

```text
preflight: POTENTIAL LEAK
  Potential leak at src/object_store/storage_options.rs:359 (with_static_options): grew 175.6 MiB over 103.506 s (pid 55887)
  Potential leak at conversions/std/string.rs:155 (extract): grew 165.8 MiB over 103.506 s (pid 55887)
  Potential leak at src/dataset.rs:948 (__pymethod___new____): grew 8.5 MiB over 103.506 s (pid 55887)
  Potential leak at src/object_store/providers.rs:236 ({async_fn#0}): grew 7.1 MiB over 103.506 s (pid 55887)
  Potential leak at src/object_store/storage_options.rs:361 (with_static_options): grew 5.2 MiB over 103.506 s (pid 55887)
  (4 more growing location(s) not shown (pid 55887))

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
     55887    55886 root    550.2 MiB  269.8 KiB  complete  <case>/lance-object-s...

analyses of pid 55887 (root):
=== MemSage holders ===
Coverage: partial
dict  (1 of 1 proven, allocated at workload.py:73 in main)
  Holder        : list[*] -> dict.sites
dict  (1 of 1 proven, allocated at workload.py:73 in main)
  Holder        : dict.close_ms -> _State
                : cell -> frame.timings
method  (1 of 1 proven, allocated at memsage/preflight/capture.py:768 in close)
  Holder        : frame
excluded  (1 of 1 proven, allocated at memsage/preflight/capture.py:135 in _excluded)
  Holder        : method -> frame
host-memory analyses of pid 55887 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention; memsage report --verbose

=== MemSage native memory growth (pid 55887) ===
(code locations whose live bytes rose steadily from one third of the
 capture to their highest point; the memory may still be in use)
Potential leak at src/object_store/storage_options.rs:359 (with_static_options)
  grew 175.6 MiB over 103.506 s; 249.3 MiB live in 300,000 allocations at its highest point
  Python caller: bug/lance/dataset.py:908 (__init__)
  called from: src/dataset/builder.rs:337 (with_storage_options) < src/dataset.rs:1040 (new)
  held by (a search at 17.006 s into the run, when the replay counted 28.1 MiB of it live): a block allocated at src/object_store/storage_options.rs:359 (with_static_options) < src/dataset/builder.rs:337 (with_storage_options) < src/dataset.rs:1040 (new), offset 0x98 (54 of 64 sampled blocks)
    < a block allocated at src/dataset/builder.rs:336 (with_storage_options) < src/dataset.rs:1040 (new) < src/dataset.rs:935 (__pymethod___new____), offset 0x28 (61 of 61 sampled blocks)
    < a block allocated at src/object_store/providers.rs:333 ({async_fn#0}) < lance-io/src/object_store.rs:713 ({async_fn#0}) < lance-io/src/object_store.rs:649 ({async_fn#0}), offset 0x2d78 (61 of 61 sampled blocks)
    < a block allocated at src/object_store/providers.rs:236 ({async_fn#0}) < src/object_store/providers.rs:328 ({async_fn#0}) < lance-io/src/object_store.rs:713 ({async_fn#0}), offset 0xa8 (1 of 1 sampled blocks)
    (the chain ends here: the next holder is a site the chain has passed already)
  (at the program's exit its blocks had been freed)
Potential leak at conversions/std/string.rs:155 (extract)
  grew 165.8 MiB over 103.506 s; 235.3 MiB live in 120,000 allocations at its highest point
  Python caller: bug/lance/dataset.py:908 (__init__)
  called from: src/dataset.rs:948 (__pymethod___new____)
  called from: src/dataset.rs:942 (__pymethod___new____)
  held by (a search at 17.006 s into the run, when the replay counted 26.6 MiB of it live): a block allocated at src/dataset.rs:948 (__pymethod___new____), offset 0x8 (64 of 64 sampled blocks)
    < a block allocated at src/object_store/storage_options.rs:361 (with_static_options) < src/dataset/builder.rs:337 (with_storage_options) < src/dataset.rs:1040 (new), offset 0x50 (64 of 64 sampled blocks)
    < a block allocated at src/dataset/builder.rs:336 (with_storage_options) < src/dataset.rs:1040 (new) < src/dataset.rs:935 (__pymethod___new____), offset 0x20 (64 of 64 sampled blocks)
    < a block allocated at src/object_store/providers.rs:333 ({async_fn#0}) < lance-io/src/object_store.rs:713 ({async_fn#0}) < lance-io/src/object_store.rs:649 ({async_fn#0}), offset 0x96f0 (64 of 64 sampled blocks)
    < a block allocated at src/object_store/providers.rs:236 ({async_fn#0}) < src/object_store/providers.rs:328 ({async_fn#0}) < lance-io/src/object_store.rs:713 ({async_fn#0}), offset 0xa8 (1 of 1 sampled blocks)
    (the chain ends here: the next holder is a site the chain has passed already)
  (at the program's exit its blocks had been freed)
Potential leak at src/dataset.rs:948 (__pymethod___new____)
  grew 8.5 MiB over 103.506 s; 12.1 MiB live in 60,000 allocations at its highest point
  Python caller: bug/lance/dataset.py:908 (__init__)
  held by (a search at 17.006 s into the run, when the replay counted 1.4 MiB of it live): a block allocated at src/object_store/storage_options.rs:361 (with_static_options) < src/dataset/builder.rs:337 (with_storage_options) < src/dataset.rs:1040 (new), offset 0x50 (64 of 64 sampled blocks)
    < a block allocated at src/dataset/builder.rs:336 (with_storage_options) < src/dataset.rs:1040 (new) < src/dataset.rs:935 (__pymethod___new____), offset 0x20 (64 of 64 sampled blocks)
    < a block allocated at src/object_store/providers.rs:333 ({async_fn#0}) < lance-io/src/object_store.rs:713 ({async_fn#0}) < lance-io/src/object_store.rs:649 ({async_fn#0}), offset 0x2d78 (64 of 64 sampled blocks)
    < a block allocated at src/object_store/providers.rs:236 ({async_fn#0}) < src/object_store/providers.rs:328 ({async_fn#0}) < lance-io/src/object_store.rs:713 ({async_fn#0}), offset 0xa8 (1 of 1 sampled blocks)
    (the chain ends here: the next holder is a site the chain has passed already)
  (at the program's exit its blocks had been freed)
Potential leak at src/object_store/providers.rs:236 ({async_fn#0})
  grew 7.1 MiB over 103.506 s; 10.1 MiB live in 60,000 allocations at its highest point
  Python caller: bug/lance/dataset.py:908 (__init__)
  called from: src/object_store/providers.rs:328 ({async_fn#0}) < lance-io/src/object_store.rs:713 ({async_fn#0})
  held by (a search at 17.006 s into the run, when the replay counted 1.1 MiB of it live): a block allocated at src/object_store/providers.rs:333 ({async_fn#0}) < lance-io/src/object_store.rs:713 ({async_fn#0}) < lance-io/src/object_store.rs:649 ({async_fn#0}), offset 0x79a80 (50 of 64 sampled blocks)
    (the chain ends here: the next holder is a site the chain has passed already)
  no reference found in the scanned memory: 11 of 64 sampled blocks (recorded blocks, globals, the main stack; consistent with lost memory, but unrecorded or unreadable memory and encoded pointers may still hold one)
  (at the program's exit its blocks had been freed)
Potential leak at src/object_store/storage_options.rs:361 (with_static_options)
  grew 5.2 MiB over 103.506 s; 7.3 MiB live in 60,000 allocations at its highest point
  Python caller: bug/lance/dataset.py:908 (__init__)
  called from: src/dataset/builder.rs:337 (with_storage_options) < src/dataset.rs:1040 (new)
  held by (a search at 17.006 s into the run, when the replay counted 846.5 KiB of it live): a block allocated at src/dataset/builder.rs:336 (with_storage_options) < src/dataset.rs:1040 (new) < src/dataset.rs:935 (__pymethod___new____), offset 0x20 (64 of 64 sampled blocks)
    < a block allocated at src/object_store/providers.rs:333 ({async_fn#0}) < lance-io/src/object_store.rs:713 ({async_fn#0}) < lance-io/src/object_store.rs:649 ({async_fn#0}), offset 0xcb640 (34 of 64 sampled blocks)
    < a block allocated at src/object_store/providers.rs:236 ({async_fn#0}) < src/object_store/providers.rs:328 ({async_fn#0}) < lance-io/src/object_store.rs:713 ({async_fn#0}), offset 0xa8 (1 of 1 sampled blocks)
    < no single holder; candidates: src/object_store/providers.rs:333 ({async_fn#0}) (29 of 64), src/dataset.rs:948 (__pymethod___new____) (6 of 64), src/object_store/storage_options.rs:359 (with_static_options) (2 of 64)
    (the chain ends here: no holder site holds most of the sampled blocks)
  (at the program's exit its blocks had been freed)
(4 more growing location(s) not shown)
```

Key lines:

- `Potential leak at src/object_store/storage_options.rs:359 (with_static_options): grew 175.6 MiB
  over 103.506 s`, `300,000 allocations`, Python caller `dataset.py:908 (__init__)`.
- `Potential leak at conversions/std/string.rs:155 (extract): grew 165.8 MiB`: the option strings
  themselves.
- `held by ...: a block allocated at src/object_store/storage_options.rs:359 ... < a block allocated
  at src/dataset/builder.rs:336 ... < a block allocated at src/object_store/providers.rs:333`
  (61 of 61 sampled blocks): the chain ends in the object-store provider's state.
- `(at the program's exit its blocks had been freed)`: the memory is owned, not lost; it lives as
  long as the session.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --seconds 150` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.13.18, CPU workload. The capture rendered afterwards with `memsage report`. This run made 30,000 opens, half the 60,000 of the runs above.

```text
POTENTIAL LEAK
  Potential leak at src/object_store/storage_options.rs:359 (with_static_options): grew 91.1 MiB over 2.563 s (pid
  937101)
  Potential leak at conversions/std/string.rs:155 (extract): grew 86.0 MiB over 2.563 s (pid 937101)
  Potential leak at src/dataset.rs:948 (__pymethod___new____): grew 4.4 MiB over 2.563 s (pid 937101)
  Potential leak at src/object_store/providers.rs:236 ({async_fn#0}): grew 3.7 MiB over 2.563 s (pid 937101)
  Potential leak at src/object_store/storage_options.rs:361 (with_static_options): grew 2.7 MiB over 2.563 s (pid
  937101)
  (4 more growing location(s) not shown (pid 937101))

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
    937101   937100 root    275.4 MiB  257.6 KiB  complete  leak/lance...

analyses of pid 937101 (root):
=== MemSage holders ===
Coverage: complete
code  (2 of 2 proven, allocated at ?:?)
  Holder        : function -> module __main__.main
                : function -> module __main__.rss_mib
Random  (1 of 1 proven, allocated at lib/python3.13/tempfile.py:148 in rng)
  Holder        : _RandomNameSequence -> module tempfile._name_sequence
str  (1 of 1 proven, allocated at ?:?)
  Root          : __main__.__doc__
                : via dict.__doc__ -> str
                : 1 of 1 climbed
  Holder        : dict.__doc__ -> module.__dict__
re.Pattern  (1 of 1 proven, allocated at lib/python3.13/re/_compiler.py:764 in compile)
  Holder        : dict[key] -> module re._cache
                : dict[key] -> module re._cache2
host-memory analyses of pid 937101 not shown (no finding, not judged, or information only): delayed frees, peak contributors, metadata tax, retention; memsage report --verbose

=== MemSage native memory growth (pid 937101) ===
(code locations whose live bytes rose steadily from one third of the
 capture to their highest point; the memory may still be in use)
Potential leak at src/object_store/storage_options.rs:359 (with_static_options)
  grew 91.1 MiB over 2.563 s; 124.6 MiB live in 150,000 allocations at its highest point
  Python caller: bug/lance/dataset.py:908 (__init__)
  called from: src/dataset/builder.rs:337 (with_storage_options) < src/dataset.rs:1040 (new)
  held by: not searched (run again with --native-holders to search for what holds it)
Potential leak at conversions/std/string.rs:155 (extract)
  grew 86.0 MiB over 2.563 s; 117.7 MiB live in 60,000 allocations at its highest point
  Python caller: bug/lance/dataset.py:908 (__init__)
  called from: src/dataset.rs:948 (__pymethod___new____)
  called from: src/dataset.rs:942 (__pymethod___new____)
  held by: not searched (run again with --native-holders to search for what holds it)
Potential leak at src/dataset.rs:948 (__pymethod___new____)
  grew 4.4 MiB over 2.563 s; 6.1 MiB live in 30,000 allocations at its highest point
  Python caller: bug/lance/dataset.py:908 (__init__)
  held by: not searched (run again with --native-holders to search for what holds it)
Potential leak at src/object_store/providers.rs:236 ({async_fn#0})
  grew 3.7 MiB over 2.563 s; 5.0 MiB live in 30,000 allocations at its highest point
  Python caller: bug/lance/dataset.py:908 (__init__)
  called from: src/object_store/providers.rs:328 ({async_fn#0}) < lance-io/src/object_store.rs:713 ({async_fn#0})
  held by: not searched (run again with --native-holders to search for what holds it)
Potential leak at src/object_store/storage_options.rs:361 (with_static_options)
  grew 2.7 MiB over 2.563 s; 3.7 MiB live in 30,000 allocations at its highest point
  Python caller: bug/lance/dataset.py:908 (__init__)
  called from: src/dataset/builder.rs:337 (with_storage_options) < src/dataset.rs:1040 (new)
  held by: not searched (run again with --native-holders to search for what holds it)
(4 more growing location(s) not shown)
```

### How MemSage points to the problem

The reports show memory growing with every dataset open and attribute it to Lance's Rust code that
clones the storage options (`with_static_options`) and to the strings extracted for them; `preflight`
follows the holders from those clones to blocks allocated in the object-store provider. Retained
copies of storage options, one per open, held by the object-store layer, point to something that
keeps per-options state for the life of the session: the object-store cache, whose key contains the
options. From there a user finds that the registry never removes dead entries for keys it does not
see again, which is what PR #10385 fixes.

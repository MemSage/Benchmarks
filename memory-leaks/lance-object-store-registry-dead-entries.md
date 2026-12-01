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

**Reported.** `memsage preflight` reported a `POTENTIAL LEAK` in Lance's Rust code at
`src/object_store/storage_options.rs:359` (`with_static_options`), 175.6 MiB over 104 s, and at the
key strings, `conversions/std/string.rs:155`, 165.8 MiB. `memsage run` reported
`POTENTIAL MEMORY LEAK DETECTED (1 suspect)`, the growing site `LanceDataset.__init__`
(`dataset.py:908`), the Python call that opens a dataset.

### How it was run

One run of the bug per mode, plain (host-memory) modes.

| | `run` | `preflight` |
|---|---|---|
| MemSage build | `743b5167` (2026-11-26) | `b90b17cc` (2026-11-27) |
| Python | CPython 3.13.18 | CPython 3.13.18 |
| Libraries | Lance at `03ba7e743`, built from source with line tables; pyarrow 26.0.1 | same |
| Hardware | x86_64 Linux, CPU workload | same |

### What MemSage reported on the bug

- `preflight` (`b90b17cc`): `POTENTIAL LEAK` at `src/object_store/storage_options.rs:359`
  (`with_static_options`), 175.6 MiB over 104 s, and `conversions/std/string.rs:155`, 165.8 MiB.
- `run` (`743b5167`): `POTENTIAL MEMORY LEAK DETECTED (1 suspect)`, the growing site
  `LanceDataset.__init__` (`dataset.py:908`).

### How MemSage points to the problem

The report shows memory growing with every dataset open and attributes it to Lance's Rust code that
clones the storage options (`with_static_options`) and to the strings extracted for them. Retained
copies of storage options, one per open, point to something that keeps per-options state for the
life of the session: the object-store cache, whose key contains the options. From there a user finds
that the registry never removes dead entries for keys it does not see again, which is what
PR #10385 fixes.

### Control

Not rerun on the 2026-11-26/27 builds. On 2026-11-07, with an earlier MemSage build (`705ff3e2`),
`memsage run` on the fixed build opened no growth window and reported `NO LEAK DETECTED`, and the
`preflight` capture held 5.54 MiB at its high-water mark against 275.39 MiB for the bug. That build
did not report the bug: `run` was `LEAK CHECK INCONCLUSIVE`, and the `preflight` report showed nothing;
the registry insert line (`providers.rs:333`, 13.56 MiB) was visible only by reading the capture file.

### What the report does and does not say

- It names the Rust lines that allocate the retained storage-options copies, across the Python/Rust
  boundary.
- It does not name the holder, the registry's `HashMap`, or the cache insert line.
- `run` names only the Python call that opens the dataset.

### Verification record

| Date | Build | Run | Outcome |
|---|---|---|---|
| 2026-11-07 | none | bug and fixed, 40,000 opens | 9.544 vs 0.0 KiB per open |
| 2026-11-07 | `705ff3e2` | `run` and `preflight`, bug x1, fixed x1 | bug not reported (`LEAK CHECK INCONCLUSIVE`); fixed `NO LEAK DETECTED` |
| 2026-11-26 | `743b5167` | `run`, bug x1 | `POTENTIAL MEMORY LEAK DETECTED (1 suspect)` at `LanceDataset.__init__` |
| 2026-11-27 | `b90b17cc` | `preflight`, bug x1 | `POTENTIAL LEAK` at `storage_options.rs:359`, 175.6 MiB |

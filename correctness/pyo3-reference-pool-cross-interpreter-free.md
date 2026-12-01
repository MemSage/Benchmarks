# PyO3: a process-global reference pool frees across interpreter arenas

[← correctness](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Correctness (wrong results or corrupted state) |
| Application | A PyO3 fork with per-interpreter state (pyo3 0.29 via the fork, pinned at commit `17b64a5e`), a minimal Rust extension built against it, CPython 3.14.4 |
| Upstream report | None public. The fork is not publicly reachable; there is no upstream fix commit |
| Fix / control | No fix. The control is the same binary with one interpreter (`N=1`), so the interpreter count is the only variable |
| MemSage status | Reported |

### Summary

PyO3's deferred-free list (its reference pool) is one process-global queue. An owned reference handed
to a thread that never attached to the creating interpreter is released by whichever interpreter drains
the queue. Since CPython 3.12 each interpreter has its own object-allocator arenas, so that release
returns the block to an allocator that never owned it and corrupts the heap. With four interpreters the
process died in 3 of 3 runs (`free(): invalid size` in 1 of 3, silent SIGSEGV otherwise); with one
interpreter it ran clean through 23,722,432 deallocations.

### Root cause

A `static SINK` holds a `Sender<Py<PyAny>>` consumed by a thread that never attaches to the creating
interpreter. Dropping a `Py<PyAny>` there enters PyO3's global pool, and the decref later lands under
whichever interpreter is current. CPython 3.12 gave `PyInterpreterState` its own
`struct _obmalloc_state obmalloc`, so arenas became per-interpreter; on 3.11, which shares one set of
arenas, the same release goes to the right place and nothing is corrupted.

### Reproduction

- A minimal extension built against the fork, and a workload that runs N subinterpreters for a fixed
  time; no interpreter is destroyed, and the workload ends in `os._exit(0)`, so a crash happens while
  running, not during finalization.
- Bug: `N=4`, 10 seconds, 3 repeats. Control: `N=1`, same extension and workload.
- Deviation noted by the case: on CPython 3.14 the reproducer's interpreters could be torn down as each
  worker returned. A corrected workload that keeps every interpreter alive exists, but the recorded
  results below come from the unmodified reproducer and were not rerun with it.
- Runtime: Linux x86_64, CPython 3.14.4.

### Measured impact

Measured without MemSage, one recorded run on 2026-10-15:

| | Control (`N=1`) | Bug (`N=4`) |
|---|---|---|
| Exits normally | yes | no, 3 of 3 repeats |
| Deallocations | 23,722,432 | n/a (process dies) |
| Cross-interpreter deallocations counted by the workload | 0 | n/a (process dies first) |
| Allocator abort (`free(): invalid size`) | no | 1 of 3; the other deaths are silent SIGSEGV |

### Limitations

- No fixed build; the control isolates the interpreter count, not a patch.
- The extension needs the fork, which is not publicly reachable.
- The bug arm is a race: 2 of 2 and 3 of 3 deaths have both been observed, and a clean run at lower
  interpreter counts.
- One recorded run on one host.

## Part 2: MemSage report

### Verdict

**Reported.** Under MemSage, the four-interpreter bug run produced one cross-interpreter free finding:
a block in an arena owned by interpreter 4 was freed by interpreter 2. A separate correct program, run
under MemSage as the false-positive control, gave no finding; the check was installed there, but it saw
no candidate frees, so that run shows the check is silent on correct code rather than that it judged
any frees.

### How it was run

Under MemSage's runtime monitoring, one full run on 2026-10-15: the bug arm (`N=4`, 10 s) under MemSage,
and the false-positive probe under MemSage. The extension needs glibc's
`glibc.rtld.optional_static_tls` tunable to load under MemSage.

| | |
|---|---|
| MemSage | 1.19.3 |
| Python | CPython 3.14.4 |
| Library | pyo3 0.29 via the PyO3 fork at `17b64a5e`; a minimal reproducer extension |
| Platform | Linux x86_64 |

### What MemSage reported on the bug

One `cross-interpreter free` finding:

| | |
|---|---|
| What | a block freed into an arena that a different interpreter owns |
| Owner | interpreter 4 (the arena's interpreter) |
| Freer | interpreter 2 (the interpreter current at the free) |
| Location | the block's and the arena's addresses (they vary between runs) |

### How MemSage points to the problem

The finding names both sides of the free: the interpreter that owns the arena, where the memory came
from, and a different interpreter performing the free, where the crash later appears. A free under the
wrong interpreter points the user to code that releases Python objects without being attached to their
interpreter, which here is PyO3's process-global reference pool draining deferred decrefs under
whichever interpreter is current. There is no upstream fix to compare with.

### Control

- The `N=1` control was run without MemSage only: clean, 23,722,432 deallocations, 0 cross-interpreter
  deallocations.
- The false-positive control, a correct program that never frees across interpreters, under MemSage:
  0 findings; the check was installed (14 regions snapshotted), examined 0 candidate frees, and skipped
  2 frees unexamined under ledger contention.

### What the report does and does not say

- It reports the wrong-owner free with both interpreters; it does not name the PyO3 code path.
- Coverage could not be measured on the bug arm, which crashes before the check prints its counters;
  it was measured on the probe, which produced no candidate frees.
- The check skipped 1 to 2 frees under contention in observed runs: a coverage gap in the check.
- One run; the bug is a race.

### Verification record

| Date | MemSage | Run | Outcome |
|---|---|---|---|
| 2026-10-15 | none | control `N=1` | clean, 23,722,432 deallocations |
| 2026-10-15 | none | bug `N=4`, 3 repeats | died 3/3; allocator abort 1/3 |
| 2026-10-15 | 1.19.3 | bug `N=4` | 1 finding: owned by interpreter 4, freed by 2 |
| 2026-10-15 | 1.19.3 | false-positive probe | 0 findings; 0 candidates, 2 skipped |

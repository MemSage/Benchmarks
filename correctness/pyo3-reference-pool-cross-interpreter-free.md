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

**Reported.** Under `memsage run`, the four-interpreter bug run produced one cross-interpreter free
finding: a block in an arena owned by interpreter 4 was freed by interpreter 2.

### How it was run

Under MemSage's runtime monitoring (`memsage run`), one full run on 2026-10-15: the bug arm (`N=4`,
10 s) through the case's controller. The extension needs glibc's `glibc.rtld.optional_static_tls`
tunable to load under MemSage.

| | |
|---|---|
| Python | CPython 3.14.4 |
| Library | pyo3 0.29 via the PyO3 fork at `17b64a5e`; a minimal reproducer extension |
| Platform | Linux x86_64 |

### memsage run report

`memsage run` on the bug (`N=4`), 2026-10-15. Excerpt as recorded; the full report was
not kept. This is the case controller's summary of the run, which quotes MemSage's finding; its first
line (the extension's path) is left out.

```text
=== pyo3-reference-pool-cross-interpreter-free ===
  control  N=1            clean  (cross=0, deallocs=23722432)
  bug      N=4            died 3/3, allocator abort 1/3
  diagnosis               1 cross-interpreter free finding(s)
      block 0x7676c97695f0 in arena 0x7676c96ff000 owned by interpreter 4, freed by 2
  check installed         14 regions snapshotted
  frees examined          0 candidates, 0 pool headers read, 0 reported, 2 SKIPPED unexamined
  false positives N=1     0
```

Key lines:

- `diagnosis 1 cross-interpreter free finding(s)`: MemSage's finding on the bug run.
- `owned by interpreter 4, freed by 2`: both sides of the free, the arena's owner and the interpreter
  current at the free.
- `check installed` and `frees examined` are the check's counters, which the case reads from the
  false-positive probe: the bug arm crashes before the check can print them.

### memsage preflight report

Not run for this case.

### memsage preflight report: rerun on main, 2026-12-06

`memsage preflight` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-06, on CPython 3.14.10. **This run did not report the bug.** The bug reproduced (the case's oracle saw a cross-interpreter dealloc), and the target died with SIGSEGV before MemSage's report was closed. The capture has no finding. This check depends on timing.

```text
captured processes: incomplete
       pid     ppid kind         peak    at exit  state  command
   1267420  1267396 root     17.8 MiB   17.7 MiB  exited_without_close  <path>
```

### How MemSage points to the problem

The finding names both sides of the free: the interpreter that owns the arena, where the memory came
from, and a different interpreter performing the free, where the crash later appears. A free under the
wrong interpreter points the user to code that releases Python objects without being attached to their
interpreter, which here is PyO3's process-global reference pool draining deferred decrefs under
whichever interpreter is current. There is no upstream fix to compare with.

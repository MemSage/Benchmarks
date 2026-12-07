# PyO3: a deferred decref that is never applied leaks each subinterpreter's import

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | A fork of PyO3 with per-interpreter state for subinterpreters, at the parent of the fork's fix commit; a small Rust extension module (`leak7`) built against it; CPython 3.14 |
| Upstream report | A fork of PyO3; no public issue |
| Fix / control | The fork's own fix commit (built against it, the extension does not leak: +0.0 KB/round). The control used for MemSage is the same instrument importing a stdlib module (`json`) instead of the extension |
| MemSage status | Reported |

### Summary

A Rust extension takes a reference to a Python type object and never returns it. The type object's
reference count never reaches zero, so each subinterpreter that imports the extension leaks whatever
its import touched. In the reproduction, importing the extension into a new subinterpreter each round
grew RSS by 2,302.1 KB per round (12.5 -> 352.7 MB over 150 rounds), against +0.1 KB per round for
`json`.

### Root cause

In the fork, `Py<T>`'s `Drop` defers the decref to a process-wide pool unless PyO3's own attach count
is raised. CPython drops the per-interpreter type registry through a capsule destructor and an
`atexit` hook, neither of which raises that count, so the deferred decrefs are never applied. A
hardware watchpoint on the leaking type object's reference count confirmed that it never reaches
zero, rather than reaching it late. The fork's fix commit applies the decrefs.

### Reproduction

- An instrument that, each round, creates a subinterpreter, imports the module under test in it and
  ends it, sampling RSS every 25 rounds.
- Bug: the `leak7` extension built against the fork at the parent of its fix. Control: `json`.
- For MemSage: 5,000 rounds under `run` and 800 under `preflight`.
- Hardware and runtime: x86_64 Linux; CPython 3.14.4 (reproduction) and 3.14.10 (2026-11-25 MemSage
  runs).

### Measured impact

Without MemSage (2026-11-13), 150 rounds:

| Module | RSS slope | RSS over 150 rounds |
|---|---|---|
| `json` (control) | +0.1 KB/round | 12.5 -> 15.1 MB |
| `leak7` (bug) | +2,302.1 KB/round | 12.5 -> 352.7 MB |
| `leak7` built at the fork's fix | +0.0 KB/round | not recorded |

Under MemSage at 5,000 rounds the bug's RSS reached 8,913.8 MB in 33 s.

### Limitations

- The extension needs the fork at the parent of its fix; there is no public issue or released
  version.
- The control is a different module, not a fixed build, for the MemSage runs.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run` reported `POTENTIAL MEMORY LEAK DETECTED (1 suspect)`: a growing site in
the import machinery, in subinterpreters, whose native stack ends in
`pyo3::pyclass::create_type_object` in the extension `leak7.so`. `memsage preflight` reported a
`POTENTIAL LEAK` at `leak7.so` (`pyo3::pyclass::create_type_object::inner`), 13.9 MiB over 27 s.

### How it was run

One run of the bug per mode, run by hand on the case's `leak7_test.py` (not through `load.py`), plain
(host-memory) modes: `run` on 2026-11-30, `preflight` on 2026-11-25.

| | `run --no-live` | `preflight` |
|---|---|---|
| MemSage build | captured with a development build of 2026-11-29; the report was rendered on 2026-12-04 with a development build of that day | an earlier development build, run on 2026-11-25 |
| Python | CPython 3.14.10 | CPython 3.14.10 |
| Libraries | `leak7` built against the PyO3 fork | same |
| Hardware | x86_64 Linux, CPU only | same |
| Rounds | 5,000 (38 s) | 800 |

On the build used for `preflight`, `run` was `LEAK CHECK INCONCLUSIVE` on this program: the
allocations are made in subinterpreters it did not then cover. The builds used for the `run` capture
and its rendering name their growing sites from samples.

### memsage run report

`memsage run --no-live`, 2026-11-30, rendered on 2026-12-04 with `memsage report`. The program
exited 0.

```text
memsage · run · overhead not measured   collector 10.6 ms CPU/s, peak RSS 35.2 MiB
────────────────────────────────────────────────────────────────────────────

CPU MEMORY
  host peak       8,908.1 MiB       highest sampled cgroup usage across the run (every process in it); latest cgroup
                                    /user.slice/user-1001.slice/user@1001.service/app.slice/
                                    run-r80814791c5684e179b975592aeeaaa6b.scope, now 49.4 MiB; least headroom 40,910.6
                                    MiB at
                                    /user.slice/user-1001.slice/user@1001.service/app.slice/
                                    run-r80814791c5684e179b975592aeeaaa6b.scope
  host forecast   245.5 MiB/s       cgroup
                                    /user.slice/user-1001.slice/user@1001.service/app.slice/
                                    run-r80814791c5684e179b975592aeeaaa6b.scope rising toward its 40,960.0 MiB limit;
                                    about 163 s left when warned; a forecast, not an OOM
  process peak    8,925.5 MiB       the root process's own highest resident memory (the kernel's high-water mark, VmHWM)
  peak sampled    8,921.6 MiB       highest RSS sampled at an allocation or a big block's free, 3.9 MiB below the
                                    high-water mark; running then: no Python stack (other interpreter)

WINDOWS
  windows         10 opened         none deferred
  results         11 retained       0 evicted
  window 3        host_high_water   sites ok
  window 4        host_high_water   sites ok
  window 5        host_high_water   sites ok
  window 6        host_high_water   sites ok
  window 7        host_high_water   sites ok
  window 8        host_high_water   sites ok
  window 9        host_high_water   sites ok
  window 10       host_growth       interrupted: exit; holders ok, sites ok
  window 10 site 1
                  42.3 MiB          _call_with_frames_removed (<frozen importlib._bootstrap>:491) <-
                                    ExtensionFileLoader.exec_module (<frozen importlib._bootstrap_external>:1065)
                                    (estimated from samples)
  window 10 site 2
                  4.5 MiB           _call_with_frames_removed (<frozen importlib._bootstrap>:491) <-
                                    ExtensionFileLoader.exec_module (<frozen importlib._bootstrap_external>:1065)
                                    (estimated from samples)
  window 10 site 3
                  0.5 MiB           _call_with_frames_removed (<frozen importlib._bootstrap>:491) <-
                                    FrozenImporter.exec_module (<frozen importlib._bootstrap>:1178) (estimated from
                                    samples)
  window 10 site 4
                  0.5 MiB           _compile_bytecode (<frozen importlib._bootstrap_external>:513) <-
                                    SourceLoader.get_code (<frozen importlib._bootstrap_external>:892) (estimated from
                                    samples)
  window 10 site 5
                  0.3 MiB           _call_with_frames_removed (<frozen importlib._bootstrap>:491) <-
                                    ExtensionFileLoader.create_module (<frozen importlib._bootstrap_external>:1057)
                                    (estimated from samples)

PROCESSES
  root            pid 7206          ended, exit 0
  joined          0 processes       no other Python process joined

NEXT
  → inspect the host and process detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  ⚠  POTENTIAL MEMORY LEAK DETECTED (1 suspect)                     ║
║     Evidence: potential leak at _call_with_frames_removed          ║
║               (<frozen importlib._bootstrap>:491) (in              ║
║               subinterpreters, sampled)                            ║
╚════════════════════════════════════════════════════════════════════╝
  Process       : resident memory grew about 8,964.5 MiB in 38 s (235.6 MiB/s,
                  steadily); up to 99% of a window's allocations were made in
                  interpreters MemSage does not cover. Not proof of a leak:
                  caches and fragmentation grow it too
Suspect #1  [GROWING SITE]  _call_with_frames_removed (<frozen importlib._bootstrap>:491) (in subinterpreters, sampled)
  Evidence      : potential leak at _call_with_frames_removed (<frozen
                  importlib._bootstrap>:491) (in subinterpreters, sampled); in 3
                  growth windows
  Window 2      : about 4.5 MiB not freed of about 6.0 MiB allocated, estimated
                  from 18 samples; 60% of its first-half bytes kept (cut:
                  deadline)
  Window 9      : about 4.8 MiB not freed of about 5.0 MiB allocated, estimated
                  from 19 samples; retention not measured (cut: deadline)
  Window 10     : about 42.3 MiB not freed of about 50.3 MiB allocated,
                  estimated from 169 samples; 85% of its first-half bytes kept
  Window 10     : about 4.5 MiB not freed of about 7.5 MiB allocated, estimated
                  from 18 samples; 69% of its first-half bytes kept
  Called from   : ExtensionFileLoader.exec_module (<frozen
                  importlib._bootstrap_external>:1065) <- _load_unlocked
                  (<frozen importlib._bootstrap>:938) <- _find_and_load_unlocked
                  (<frozen importlib._bootstrap>:1342)
  Native stack  : PyType_GenericAlloc in python3.14 <- PyType_FromMetaclass in
                  python3.14 <-
                  pyo3::pyclass::create_type_object::create_type_object::inner
                  in leak7.so <-
                  pyo3::pyclass::create_type_object::create_type_object in
                  leak7.so (8 of 19 unwound samples)
  Native stack  : PyType_GenericAlloc in python3.14 <- PyType_FromMetaclass in
                  python3.14 <-
                  pyo3::pyclass::create_type_object::create_type_object::inner
                  in leak7.so <-
                  pyo3::pyclass::create_type_object::create_type_object in
                  leak7.so (7 of 19 unwound samples)
  Native stack  : PyType_GenericAlloc in python3.14 <- PyType_FromMetaclass in
                  python3.14 <-
                  pyo3::pyclass::create_type_object::create_type_object::inner
                  in leak7.so <-
                  pyo3::pyclass::create_type_object::create_type_object in
                  leak7.so (4 of 19 unwound samples)
Status: POTENTIAL MEMORY LEAK DETECTED (1 suspect)
```

Key lines:

- `Process : resident memory grew about 8,964.5 MiB in 38 s (235.6 MiB/s, steadily)`.
- `Suspect #1 [GROWING SITE] _call_with_frames_removed (<frozen importlib._bootstrap>:491) (in
  subinterpreters, sampled)`, in 3 growth windows, `about 42.3 MiB not freed of about 50.3 MiB
  allocated` in the largest: memory allocated while importing the extension into each interpreter.
- `Native stack : PyType_GenericAlloc ... <- PyType_FromMetaclass ... <-
  pyo3::pyclass::create_type_object::create_type_object::inner in leak7.so` (19 of 19 samples): the
  kept memory is the type objects PyO3 creates.

### memsage preflight report

`memsage preflight`, 2026-11-25, rendered afterwards with `memsage report`.

```text
preflight: POTENTIAL LEAK
  Potential leak at .build/lib/leak7.so (pyo3::pyclass::create_type_object::create_type_object::inner): grew 13.9 MiB over 27.068 s (pid 1013123)
  Potential leak at .build/lib/leak7.so (pyo3::err::PyErr::new_type): grew 1.1 MiB over 27.068 s (pid 1013123)

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
   1013123  1013122 root     28.2 MiB   25.2 MiB  complete  <case>/pyo3-deferred-...

analyses of pid 1013123 (root):

=== MemSage delayed-free report ===
delayed-free conclusions unavailable(not_managed): big blocks are recorded where the allocator put them, so their accesses are not probed

=== MemSage allocator-region triage (glibc arenas) ===
persistent waste peaked at 570 MiB (RSS far above live bytes, sustained)
6 arenas; 1 carry 95% of live bytes
lazy (returned by one malloc_trim, no restart needed): 0 MiB
pinned (survives trim - holes under live blocks): 570 MiB
levers, in order of cost:
  1. call malloc_trim() periodically, or lower MALLOC_TRIM_THRESHOLD - recovers the lazy 0 MiB, effective now
  2. MALLOC_ARENA_MAX=2 on next start (95% of live bytes fit in 1 arenas; capping there trades little contention)

=== MemSage peak-memory contributors ===
(who was present at the highest RSS observed - co-residency,
 not confirmed waste; see each entry's note for what, if
 anything, was actually observed about its access)
no large objects observed at any recorded memory peak
[memsage] delayed-free details written to <output>/allocations.bin.delayed_free.json
P13 metadata tax: what instances cost before they carry anything
  per-instance costs measured on this interpreter (2000 instances per shape, spread 1.7%), not modelled:
  sys.getsizeof cannot see the inline attribute values on 3.11+, so it is reported
  as the object column and is a floor, never the cost.
  covered heap: 7.1 MiB over 34,882 GC-tracked objects, 0% of RSS.
  Untracked builtins (int, str, bytes, untracked tuples and dicts) and non-GC native
  objects are outside that, and are not estimated: there is no sample of them to extrapolate.
  1,335 instances belong to types wider than the interpreter's own layout
  explains, so C code laid them out: no cost figure here, and __slots__ is not available to them.
Retention screening: 0 site(s) with an unexplained residual, 0 clean, 41 sample(s), 0 candidate death(s)
  precision: REDUCED_PRECISION (polling_only)
  note: screened population: big-object registry owners only (allocations at or above the big-object threshold, default 16 MiB)
  limit: polling evidence only: a residual proves the holder is not traversable, never that it is native

=== MemSage holders ===
Coverage: partial
list  (246 of 246 proven, allocated at concurrent/interpreters/__init__.py:221 in exec)
  Holder        : tuple[*]
list  (246 of 246 proven, allocated at concurrent/interpreters/__init__.py:221 in exec)
  Holder        : tuple[*]
list  (243 of 243 proven, allocated at concurrent/interpreters/__init__.py:221 in exec)
  Holder        : tuple[*]
Interpreter  (1 of 1 proven, allocated at concurrent/interpreters/__init__.py:135 in __new__)
  Holder        : dict.it -> module.__dict__
KeyedRef  (1 of 1 proven, allocated at weakref.py:290 in __new__)
  Holder        : dict[key] -> WeakValueDictionary

=== MemSage native memory growth (pid 1013123) ===
(code locations whose live bytes rose steadily from one third of the
 capture to their highest point; the memory may still be in use)
Potential leak at .build/lib/leak7.so (pyo3::pyclass::create_type_object::create_type_object::inner)
  grew 13.9 MiB over 27.068 s; 21.4 MiB live in 140,032 allocations at its highest point
  Python caller: <frozen importlib._bootstrap>:491 (_call_with_frames_removed)
  called from: .build/lib/leak7.so (pyo3::pyclass::create_type_object::create_type_object) < .build/lib/leak7.so (pyo3::sync::per_interpreter::PerInterpreterCell<T>::get_or_try_init)
Potential leak at .build/lib/leak7.so (pyo3::err::PyErr::new_type)
  grew 1.1 MiB over 27.068 s; 1.6 MiB live in 8,802 allocations at its highest point
  Python caller: <frozen importlib._bootstrap>:491 (_call_with_frames_removed)
  called from: .build/lib/leak7.so (pyo3::sync::per_interpreter::PerInterpreterCell<T>::get_or_init) < .build/lib/leak7.so (pyo3::err::PyErr::take)
```

Key lines:

- `Potential leak at .build/lib/leak7.so (pyo3::pyclass::create_type_object::create_type_object::inner):
  grew 13.9 MiB over 27.068 s`, `140,032 allocations`, called from `PerInterpreterCell<T>::get_or_try_init`:
  type objects created once per interpreter and never freed.
- `Potential leak at .build/lib/leak7.so (pyo3::err::PyErr::new_type): grew 1.1 MiB`: the
  extension's exception types, also per interpreter.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.14.10, CPU workload. The capture rendered afterwards with `memsage report`.

```text
POTENTIAL LEAK
  Potential leak at .build/lib/leak7.so (pyo3::pyclass::create_type_object::create_type_object::inner): grew 13.9 MiB
  over 28.201 s (pid 937375)
  Potential leak at .build/lib/leak7.so (pyo3::err::PyErr::new_type): grew 1.1 MiB over 28.201 s (pid 937375)

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
    937375   937374 root     27.3 MiB   24.3 MiB  complete  leak/pyo3-...

analyses of pid 937375 (root):
=== MemSage holders ===
Coverage: partial
list  (263 of 263 proven, allocated at lib/python3.14/concurrent/interpreters/__init__.py:221 in exec)
  No root       : nothing the walk can read holds it; highest: tuple[*] -> list
  Holder        : tuple[*]
Interpreter  (1 of 1 proven, allocated at lib/python3.14/concurrent/interpreters/__init__.py:135 in __new__)
  Root          : __main__.it
                : via dict.it -> Interpreter
                : 1 of 1 climbed
  Holder        : dict.it -> module.__dict__
KeyedRef  (1 of 1 proven, allocated at lib/python3.14/weakref.py:290 in __new__)
  Root          : concurrent.interpreters._known
                : via dict._known -> WeakValueDictionary -> dict[key] ->
                  KeyedRef
                : 1 of 1 climbed
  Holder        : dict[key] -> WeakValueDictionary

=== MemSage holders ===
Coverage: partial
When: mid-run, at 10.0 s, over the completed growth window's survivors
list  (400 of 400 proven, allocated at lib/python3.14/concurrent/interpreters/__init__.py:221 in exec)
  No root       : nothing the walk can read holds it; highest: tuple[*] -> list
  Holder        : tuple[*]
                : frame
                : dict[key] -> frame.stacks
                : and 3 more holder chains (see holders.json)
int  (22 of 22 proven, allocated at ?:?)
  No root       : nothing the walk can read holds it; highest: dict -> int
  Holder        : dict
                : tuple[*] -> list[*]
                : tuple[*]
code  (1 of 1 proven, allocated at ?:?)
  No root       : nothing the walk can read holds it; highest: function -> code
  Holder        : function
  Unexplained   : 1 of 1 sampled object(s) with 2 reference(s) no holder
                  explains
host-memory analyses of pid 937375 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention; memsage report --verbose

=== MemSage native memory growth (pid 937375) ===
(code locations whose live bytes rose steadily from one third of the
 capture to their highest point; the memory may still be in use)
Potential leak at .build/lib/leak7.so (pyo3::pyclass::create_type_object::create_type_object::inner)
  grew 13.9 MiB over 28.201 s; 21.4 MiB live in 140,000 allocations at its highest point
  Python caller: <frozen importlib._bootstrap>:491 (_call_with_frames_removed)
  called from: .build/lib/leak7.so (pyo3::pyclass::create_type_object::create_type_object) < .build/lib/leak7.so (pyo3::sync::per_interpreter::PerInterpreterCell<T>::get_or_try_init)
  held by: not searched (run again with --native-holders to search for what holds it)
Potential leak at .build/lib/leak7.so (pyo3::err::PyErr::new_type)
  grew 1.1 MiB over 28.201 s; 1.6 MiB live in 8,800 allocations at its highest point
  Python caller: <frozen importlib._bootstrap>:491 (_call_with_frames_removed)
  called from: .build/lib/leak7.so (pyo3::sync::per_interpreter::PerInterpreterCell<T>::get_or_init) < .build/lib/leak7.so (pyo3::err::PyErr::take)
  held by: not searched (run again with --native-holders to search for what holds it)
3.6 MiB more grew in stacks with no code to charge (only the C and C++
 runtimes, Python, PyTorch, the CUDA driver or unreadable frames): not judged
```

### How MemSage points to the problem

The reports show memory that grows with each subinterpreter and is never freed, and both go past the
Python import line into the extension, to PyO3's `create_type_object`. That tells the user the leak is
the type objects PyO3 creates per interpreter, which must be outliving their interpreter. Checking
those type objects' reference counts at interpreter teardown shows they never reach zero, which leads
to the deferred decrefs that are never applied, the defect the fork's fix commit addresses.

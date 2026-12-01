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

One run of the bug per mode, 2026-11-25, run by hand.

| | `run` | `preflight` |
|---|---|---|
| MemSage build | `30fe9325` | `d4180002` |
| Python | CPython 3.14.10 | CPython 3.14.10 |
| Libraries | `leak7` built against the PyO3 fork | same |
| Hardware | x86_64 Linux, CPU only | same |
| Rounds | 5,000 (33 s) | 800 |

### What MemSage reported on the bug

- `run` (`30fe9325`): `POTENTIAL MEMORY LEAK DETECTED (1 suspect)`, `[GROWING SITE]`
  `_call_with_frames_removed (<frozen importlib._bootstrap>:491) (in subinterpreters, sampled)`, in
  4 growth windows (about 28.0 of 36.8 MiB not freed in the largest); native stack to
  `pyo3::pyclass::create_type_object` in `leak7.so`. The report also says resident memory grew about
  8,812 MiB in 33 s.
- `preflight` (`d4180002`): `POTENTIAL LEAK` at `leak7.so` (`pyo3::pyclass::create_type_object::inner`),
  13.9 MiB over 27 s, and at `PyErr::new_type`, 1.1 MiB.
- At `d4180002`, `run` was `LEAK CHECK INCONCLUSIVE`: the allocations are made in subinterpreters it
  did not then cover. Since a later build, `run` names their growing sites from samples.

### How MemSage points to the problem

The report shows memory that grows with each subinterpreter and is never freed, and its native stack
goes past the Python import line into the extension, to PyO3's `create_type_object`. That tells the
user the leak is the type objects PyO3 creates per interpreter, which must be outliving their
interpreter. Checking those type objects' reference counts at interpreter teardown shows they never
reach zero, which leads to the deferred decrefs that are never applied, the defect the fork's fix
commit addresses.

### Control

The `json` control under `run` was run once on a development build of 2026-11-25 (9,000 rounds): no
suspect, but `LEAK CHECK INCONCLUSIVE`, so it is not a clean result. The `preflight` control was not
run on that build.

### What the report does and does not say

- It names the allocating PyO3 function in the extension and that the growth is in
  subinterpreters.
- The Python line it names is the import machinery; the native stack is what points at the bug.
- The sampled bytes are far below the process's growth: windows cover part of the run and the sites
  are estimates.
- It does not name the missing decref.

### Verification record

| Date | Build | Run | Outcome |
|---|---|---|---|
| 2026-11-13 | none | bug and `json`, 150 rounds | +2,302.1 vs +0.1 KB/round |
| 2026-11-25 | `d4180002` | `run`, bug x1 | `LEAK CHECK INCONCLUSIVE` (subinterpreters not covered) |
| 2026-11-25 | development build | `run`, `json` x1 | no suspect, `LEAK CHECK INCONCLUSIVE` |
| 2026-11-25 | `30fe9325` | `run`, bug x1 | `POTENTIAL MEMORY LEAK DETECTED (1 suspect)`, stack to `create_type_object` |
| 2026-11-25 | `d4180002` | `preflight`, bug x1 | `POTENTIAL LEAK` at `create_type_object::inner`, 13.9 MiB |

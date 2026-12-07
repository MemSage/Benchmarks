# polars: importing polars into a subinterpreter retains memory every time

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | A fork of polars (polars 1.43.2) built on a PyO3 fork for subinterpreter support; CPython 3.14 |
| Upstream report | A fork of polars; no public issue |
| Fix / control | No fix. The control is the same instrument importing a stdlib module (`json`) instead of polars |
| MemSage status | Reported |

### Summary

Importing polars into a subinterpreter retains tens of KB per import that are never returned. In the
reproduction, importing polars into a new subinterpreter each round grew RSS by 43.8 KB per round
(12.5 -> 74.2 MB over 150 rounds), against +0.1 KB per round for `json`. The rate varies between runs
(43.6, 44.0 and 64.0 KB per round have been measured). One contributor is known; the rest of the cause
is not.

### Root cause

Partly known. `polars/__init__.py:46` sets the environment variable `_RJEM_MALLOC_CONF` to its own
value plus the existing one. The environment belongs to the process, so every import makes the value
39 bytes longer and the old copies stay. Unsetting the variable after each round, without MemSage,
halved the growth in separate 1,500-round runs (RSS growth from round 20 on: 126 MB with the variable
set, 63 MB unset; one run each). The 150-round figures above come from a different run. The other
half is not explained.

### Reproduction

- An instrument that, each round, creates a subinterpreter, imports the module under test in it and
  ends it, sampling RSS.
- Bug: polars from the fork. Control: `json`.
- For MemSage: 1,500 rounds under `run`.
- Hardware and runtime: x86_64 Linux; CPython 3.14.4 (reproduction) and 3.14.10 (2026-11 MemSage
  runs).

### Measured impact

Without MemSage (2026-11-13), 150 rounds:

| Module | RSS slope | RSS over 150 rounds |
|---|---|---|
| `json` (control) | +0.1 KB/round | 12.5 -> 15.6 MB |
| polars (bug) | +43.8 KB/round | 12.5 -> 74.2 MB |

### Limitations

- The cause is only partly established; there is no fix to compare against.
- The rate varies by roughly 50% between runs.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run` reported `POTENTIAL MEMORY LEAK DETECTED (1 suspect)`: the growing site
`_Environ.__setitem__` in subinterpreters, called from `polars/__init__.py:46`, the line behind about
half the growth. `memsage preflight` reported a `POTENTIAL LEAK` at `src/pages.c:177` (`os_pages_map`),
16.5 MiB over 135 s, which names no polars line.

### How it was run

One run of the bug per mode, plain (host-memory) modes, on the case's `leak7_test.py` importing polars
into a new subinterpreter each round: `run` on 2026-11-30, `preflight` on 2026-11-27.

| | `run --no-live` | `preflight` |
|---|---|---|
| MemSage build | captured with a development build of 2026-11-29; the report was rendered on 2026-12-04 with a development build of that day | 2026-11-27 |
| Rounds | 1,500 | 300 |
| Python | CPython 3.14.10 | CPython 3.14.10 |
| Libraries | polars 1.43.2 from the fork | same |
| Hardware | x86_64 Linux, CPU only | same |

### memsage run report

`memsage run --no-live`, 2026-11-30, rendered on 2026-12-04 with `memsage report`. The program
exited 0.

```text
memsage · run · overhead not measured   collector 10.2 ms CPU/s, peak RSS 36.1 MiB
────────────────────────────────────────────────────────────────────────────

CPU MEMORY
  host peak       320.5 MiB         highest sampled cgroup usage across the run (every process in it); latest cgroup
                                    /user.slice/user-1001.slice/user@1001.service/app.slice/
                                    run-rfc8ddd96fbd944ff95e58fe67d681cf3.scope, now 72.7 MiB; least headroom 40,887.3
                                    MiB at
                                    /user.slice/user-1001.slice/user@1001.service/app.slice/
                                    run-rfc8ddd96fbd944ff95e58fe67d681cf3.scope
  process peak    277.6 MiB         the root process's own highest resident memory (the kernel's high-water mark, VmHWM)
  peak sampled    277.3 MiB         highest RSS sampled at an allocation or a big block's free, 0.3 MiB below the
                                    high-water mark; running then: no Python stack (other interpreter)

WINDOWS
  windows         2 opened          2 deferred
  results         3 retained        0 evicted
  window 1        host_growth       sites ok
  window 2        host_growth       holders ok, sites ok
  window 2 site 1 12.3 MiB          _Environ.__setitem__ (<frozen os>:715) <- <module>
                                    (polars/__init__.py:46) (estimated from
                                    samples)
  window 2 site 2 0.8 MiB           _compile_bytecode (<frozen importlib._bootstrap_external>:511) <-
                                    SourceLoader.get_code (<frozen importlib._bootstrap_external>:892) (estimated from
                                    samples)
  window 2 site 3 0.5 MiB           _call_with_frames_removed (<frozen importlib._bootstrap>:491) <-
                                    FrozenImporter.exec_module (<frozen importlib._bootstrap>:1178) (estimated from
                                    samples)
  window 2 site 4 0.4 MiB           create
                                    (
                                    python3.14/concurrent/interpreters/__init__.py:65) <- <module>
                                    (
                                    source/leak7_test.py:20) (estimated from samples)
  window 2 site 5 0.3 MiB           <module> (<frozen os>:55) <- FrozenImporter.exec_module (<frozen
                                    importlib._bootstrap>:1179) (estimated from samples)

PROCESSES
  root            pid 6425          ended, exit 0
  joined          0 processes       no other Python process joined

NEXT
  → inspect the host and process detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  ⚠  POTENTIAL MEMORY LEAK DETECTED (1 suspect)                     ║
║     Evidence: potential leak at _Environ.__setitem__ (<frozen      ║
║               os>:715) (in subinterpreters, sampled)               ║
╚════════════════════════════════════════════════════════════════════╝
  Process       : resident memory grew about 113.7 MiB in 132 s (0.9 MiB/s,
                  steadily); up to 100% of a window's allocations were made in
                  interpreters MemSage does not cover. Not proof of a leak:
                  caches and fragmentation grow it too
Suspect #1  [GROWING SITE]  _Environ.__setitem__ (<frozen os>:715) (in subinterpreters, sampled)
  Evidence      : potential leak at _Environ.__setitem__ (<frozen os>:715) (in
                  subinterpreters, sampled); in 2 growth windows
  Window 1      : about 5.7 MiB not freed of about 5.7 MiB allocated, estimated
                  from 22 samples; 100% of its first-half bytes kept (cut:
                  deadline)
  Window 2      : about 12.3 MiB not freed of about 12.3 MiB allocated,
                  estimated from 45 samples; 100% of its first-half bytes kept
                  (cut: deadline)
  Called from   : <module> (polars/__init__.py:46) <- _call_with_frames_removed
                  (<frozen importlib._bootstrap>:491) <-
                  _LoaderBasics.exec_module (<frozen
                  importlib._bootstrap_external>:763)
  Native stack  : os_putenv in python3.14 <- _TAIL_CALL_CALL in python3.14 <-
                  _PyFunction_Vectorcall in python3.14 <- vectorcall_method in
                  python3.14 (37 of 37 unwound samples)
Status: POTENTIAL MEMORY LEAK DETECTED (1 suspect)
```

Key lines:

- `Process : resident memory grew about 113.7 MiB in 132 s (0.9 MiB/s, steadily); up to 100% of a
  window's allocations were made in interpreters MemSage does not cover`.
- `Suspect #1 [GROWING SITE] _Environ.__setitem__ (<frozen os>:715) (in subinterpreters, sampled)`,
  `100% of its first-half bytes kept` in both windows: environment writes that are never freed.
- `Called from : <module> (polars/__init__.py:46)`, native stack `os_putenv`: polars' own import
  line sets an environment variable.

### memsage preflight report

`memsage preflight`, 2026-11-27, rendered afterwards with `memsage report`.

```text
preflight: POTENTIAL LEAK
  Potential leak at src/pages.c:177 (os_pages_map): grew 16.5 MiB over 134.712 s (pid 56543)

captured processes: incomplete
       pid     ppid kind         peak    at exit  state  command
     56543    56542 root     52.7 MiB   35.9 MiB  seconds  <case>/polars-import-...
host-memory analyses of pid 56543 not shown (no finding, not judged, or information only): delayed frees, peak contributors, metadata tax, retention, holders; memsage report --verbose

=== MemSage native memory growth (pid 56543) ===
(code locations whose live bytes rose steadily from one third of the
 capture to their highest point; the memory may still be in use)
Potential leak at src/pages.c:177 (os_pages_map)
  grew 16.5 MiB over 134.712 s; 23.0 MiB live in 7 allocations at its highest point
  Python caller: <frozen importlib._bootstrap>:491 (_call_with_frames_removed)
  called from: src/pages.c:332 (_rjem_je_pages_map) < src/extent_mmap.c:24 (_rjem_je_extent_alloc_mmap)
  held by: not searched (run again with --native-holders to search for what holds it)
```

Key lines:

- `Potential leak at src/pages.c:177 (os_pages_map): grew 16.5 MiB over 134.712 s`, called from
  jemalloc's `_rjem_je_pages_map` < `_rjem_je_extent_alloc_mmap`: pages mapped by polars' bundled
  jemalloc (the `_rjem_` prefix).
- `Python caller: <frozen importlib._bootstrap>:491 (_call_with_frames_removed)`: the import, with
  no polars line.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --seconds 200` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.14.10, CPU workload. The capture rendered afterwards with `memsage report`. **This run reported no leak.** The run above did; the difference is being investigated.

```text
captured processes: incomplete
       pid     ppid kind         peak    at exit  state  command
    938332   938331 root     48.6 MiB   48.2 MiB  seconds  leak/polar...

analyses of pid 938332 (root):
=== MemSage holders ===
Coverage: partial
When: mid-run, at 10.0 s, over the completed growth window's survivors
int  (18 of 18 proven, allocated at ?:?)
  No root       : nothing the walk can read holds it; highest: dict -> int
  Holder        : dict
                : tuple[*]
bytes  (11 of 11 proven, allocated at ?:?)
  No root       : nothing the walk can read holds it; highest: list[*] -> bytes
  Holder        : list[*]
code  (1 of 1 proven, allocated at ?:?)
  No root       : nothing the walk can read holds it; highest: function -> code
  Holder        : function
  Unexplained   : 1 of 1 sampled object(s) with 2 reference(s) no holder
                  explains
host-memory analyses of pid 938332 not shown (no finding, not judged, or information only): delayed frees, peak contributors, metadata tax, retention, holders; memsage report --verbose
```

### How MemSage points to the problem

The `run` report names a growing allocation in subinterpreters made by `os.environ.__setitem__`,
called from line 46 of `polars/__init__.py`. Reading that line shows polars appending to the process
environment variable `_RJEM_MALLOC_CONF` on every import, so the value grows and old copies stay.
Unsetting the variable after each import halved the growth, which confirms this contributor. The
`preflight` report adds that pages mapped by polars' jemalloc keep growing during the imports, but
names no line in polars; the rest of the growth is not explained by either report.

# Pyronova: response objects accumulate when a worker reuses another thread's Python thread state

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | Pyronova (Rust HTTP engine with Python subinterpreter workers) at commit `caffab79`, built from source; CPython 3.14.4 |
| Upstream report | [Pyronova memory-leak investigation](https://github.com/leocaolab/pyronova/blob/main/docs/memory-leak-investigation-2026-04-19.md); fixed |
| Fix / control | Upstream commit `fc45a7f9`, which creates a fresh thread state on each worker (its `src/interp.rs` change, applied to the same tree) |
| MemSage status | Reported |

### Summary

The old Pyronova worker reuses a subinterpreter thread state (`PyThreadState`) that was created on the
main OS thread. Under load, response objects accumulate: they reach reference count zero but sit in
the workers' deferred-deallocation queues, where no deallocation runs. In the reproduction the
GC-visible response count across four workers grew from 10,001 after warm-up to 110,017 after
100,000 measured requests, one per request; with the fix it stayed at zero. Service RSS grew with the
load (1,264 MiB after 500,000 requests under `memsage run`).

### Root cause

A thread state belongs to the OS thread that created it. Reused on a worker thread, its C stack
bounds do not match the worker's actual stack, and objects released on the worker are queued for
deferred deallocation that never runs. The upstream investigation records earlier hypotheses that
were not the final cause; the fix gives each worker its own thread state.

### Reproduction

- A Pyronova service in `subinterp` execution mode with four workers; every request creates a CORS
  response. A separate client sends 10,000 warm-up requests, then 500,000 requests with 200 us
  pacing (100,000 in the October runs); GC-visible response counts are sampled in all four workers
  after warm-up and every 125,000 requests.
- Bug: the engine at `caffab79`. Control: the same with the fix's `src/interp.rs` change.
- Hardware and runtime: x86_64 Linux, CPython 3.14.4 (GIL build), Rust 1.93.1.

### Measured impact

| Run | GC-visible responses, warm-up -> final |
|---|---|
| Bug, no MemSage (2026-10-06, 100,000 requests) | 10,001 -> 110,017 |
| Bug, under MemSage (2026-11-13, 500,000 requests) | 10,001 -> 510,017 |
| Fixed, under MemSage (2026-10-06 and 2026-11-13) | 0 -> 0 |

The fixed control was recorded only under MemSage. Under `memsage preflight` the bug's service RSS
rose from 1,157 MiB at 250,000 requests to 2,037 MiB at 500,000.

### Limitations

- Single functional runs, one host; the RSS figures are under MemSage.
- These checks see GC-visible responses only, not objects at refcount zero in the queues.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run` reported `POTENTIAL MEMORY LEAK DETECTED (3 suspects)`, including
`_PyreResponse`, with evidence that these objects sit at reference count zero in deferred-deallocation
queues and that the workers' thread-state C stack bounds do not match their actual stacks.
`memsage preflight` reported a `POTENTIAL LEAK` at five lines of Pyronova's engine, the largest
`src/interp.rs:1486` (`call_handler`), 217.9 MiB.

### How it was run

One run of the bug per mode through the case's `run_bug.sh`, with the default load (500,000
requests): `run` on 2026-11-30, `preflight` on 2026-11-27.

| | `run` | `preflight` |
|---|---|---|
| MemSage build | captured with a development build of 2026-11-29; the report was rendered on 2026-12-04 with a development build of that day | 2026-11-27 |
| Python | CPython 3.14.4 | CPython 3.14.4 |
| Libraries | Pyronova at `caffab79`, built with Rust 1.93.1 | same |
| Hardware | x86_64 Linux, CPU service | same |

For `preflight`, the case's `load.py` was changed by hand to launch `memsage preflight` instead of
`memsage run`, and the service's RSS limit and exit wait were raised to 4,000 MiB and 600 s: the
service reached 2,037 MiB and took 80 s to exit while the capture was written.

### memsage run report

`memsage run` through `run_bug.sh`, 2026-11-30, rendered on 2026-12-04 with `memsage report` from
the capture it wrote. The service handled the 500,000 measured requests and exited 0. It ran in the
login session's cgroup, so `host peak` and the `/dev/shm` line count other programs of that session;
the service's own peak is `process peak 1,165.4 MiB`. A `run` of the fixed engine on 2026-11-30
reported `NO LEAK DETECTED`.

```text
memsage · run · overhead not measured   collector 11.6 ms CPU/s, peak RSS 37.9 MiB
────────────────────────────────────────────────────────────────────────────

CPU MEMORY
  host peak       5,229.3 MiB       highest sampled cgroup usage across the run (every process in it); latest cgroup
                                    /user.slice/user-1001.slice/session-57.scope, now 4,186.3 MiB; no cgroup limit
                                    recorded
  /dev/shm        0 MiB             /dev/shm/sglang_loads_07dd976c9d1c_bda6758c.shm appeared during this run and is
                                    still mapped by pid 130763
  process peak    1,165.4 MiB       the root process's own highest resident memory (the kernel's high-water mark, VmHWM)
  peak sampled    1,137.1 MiB       highest RSS sampled at an allocation or a big block's free, 28.3 MiB below the
                                    high-water mark; running then: no Python stack (other interpreter)

WINDOWS
  windows         8 opened          4 deferred
  results         12 retained       0 evicted
  window 1        host_high_water   sites ok
  window 2        host_high_water   sites ok
  window 3        host_growth       holders ok, sites ok
  window 4        host_high_water   sites ok
  window 5        host_growth       holders ok, sites ok
  window 6        hunt              holders ok, hunt ok
  window 7        host_high_water   sites ok
  window 8        host_growth       holders ok, sites ok
  window 8 site 1 11.4 MiB          no Python frames
  window 8 site 2 11.4 MiB          no Python frames
  window 8 site 3 11.4 MiB          no Python frames
  window 8 site 4 11.4 MiB          no Python frames
  window 8 site 5 3.0 MiB           no Python frames

PROCESSES
  root            pid 128759        ended, exit 0
  joined          0 processes       no other Python process joined

NEXT
  → inspect the host and process detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  ⚠  POTENTIAL MEMORY LEAK DETECTED (3 suspects)                    ║
║     Evidence: inferred from growth + object state, not observed    ║
╚════════════════════════════════════════════════════════════════════╝
Suspect #1  [PYTHON OBJECT]  dict — observed in multiple worker interpreters
  Evidence      : inferred, not observed
  Kept alive by : UNKNOWN — 1–2 reference(s) per sampled object not explained by
                  any Python holder
  Holder        : none observed
  Related native call: src/interp.rs:1486 in pyreframework_engine::interp::SubInterpreterWorker::call_handler
  Related native call: src/interp.rs:1217 in pyreframework_engine::interp::SubInterpreterWorker::parse_sky_response
  Related native call: pyo3-ffi-0.28.3/src/refcount.rs:297 in pyo3_ffi::refcount::Py_DECREF
Suspect #2  [PYTHON OBJECT]  _PyreResponse — observed in multiple worker interpreters
  Evidence      : inferred, not observed
  Kept alive by : UNKNOWN — 1 reference(s) per sampled object not explained by
                  any Python holder
  Holder        : none observed
Suspect #3  [PYTHON OBJECT]  tuple — observed in multiple worker interpreters
  Evidence      : inferred, not observed
  Kept alive by : UNKNOWN — observed at refcount zero, awaiting deferred
                  deallocation that does not run
  Holder        : none observed
Release evidence: _PyreResponse/dict/tuple objects repeatedly observed at refcount zero in deferred-deallocation queues.
Worker thread-state C stack bounds do not match their actual stacks.
Suggested check: PyThreadState binding to worker threads and deferred deallocation.
Actual holder remains unconfirmed; related calls are context only.
A hunt was not confirmed: extension objects the walk cannot traverse could hold
the subject; `memsage preflight` traverses them.
Status: POTENTIAL MEMORY LEAK DETECTED (3 suspects)
```

Key lines:

- `Suspect #2 [PYTHON OBJECT] _PyreResponse — observed in multiple worker interpreters`, `Kept alive
  by : UNKNOWN`: the accumulating response objects, with no Python holder.
- `Suspect #3 ... Kept alive by : UNKNOWN — observed at refcount zero, awaiting deferred deallocation
  that does not run`, and `Release evidence: _PyreResponse/dict/tuple objects repeatedly observed at
  refcount zero in deferred-deallocation queues`: the objects are dead but never freed.
- `Worker thread-state C stack bounds do not match their actual stacks.` and `Suggested check:
  PyThreadState binding to worker threads and deferred deallocation.`: the cause, a thread state used
  on the wrong thread.

### memsage preflight report

`memsage preflight`, 2026-11-27: the output MemSage printed when the service
exited, taken from the service log, without the service's own log lines. No separate `memsage report`
rendering was kept.

```text
preflight: recording until the target exits or 600 s (default limit; use --seconds N for longer)
preflight: POTENTIAL LEAK
  Potential leak at src/interp.rs:1486 (pyreframework_engine::interp::SubInterpreterWorker::call_handler): grew 217.9 MiB over 224.09 s (pid 158851)
  Potential leak at src/interp.rs:484 (pyreframework_engine::interp::py_str): grew 111.8 MiB over 224.09 s (pid 158851)
  Potential leak at src/interp.rs:1089 (pyreframework_engine::interp::SubInterpreterWorker::build_sky_response): grew 65.1 MiB over 224.09 s (pid 158851)
  Potential leak at src/interp.rs:1449 (pyreframework_engine::interp::SubInterpreterWorker::call_handler): grew 58.2 MiB over 222.131 s (pid 158851)
  Potential leak at src/interp.rs:505 (pyreframework_engine::interp::py_str_dict): grew 40.1 MiB over 224.09 s (pid 158851)
  (6 more growing location(s) not shown (pid 158851))
preflight advisory reports: <capture>
capture: 1 + 0 processes, 1027.8 MiB peak (root), complete
```

Key lines:

- `Potential leak at src/interp.rs:1486 (...SubInterpreterWorker::call_handler): grew 217.9 MiB over
  224.09 s`: the largest growing site, in the engine's request handler.
- `src/interp.rs:484 (...py_str)`, `:1089 (...build_sky_response)`, `:1449 (...call_handler)` and
  `:505 (...py_str_dict)`: the other engine lines that build Python strings, dicts and responses for
  each request.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.14.10, CPU workload. MemSage's output from the service log, without the service's own log lines.

```text
POTENTIAL LEAK
  Potential leak at src/interp.rs:1486 (pyreframework_engine::interp::SubInterpreterWorker::call_handler): grew 235.9
  MiB over 204.356 s (pid 951496)
  Potential leak at src/interp.rs:484 (pyreframework_engine::interp::py_str): grew 121.0 MiB over 204.356 s (pid 951496)
  Potential leak at src/interp.rs:1089 (pyreframework_engine::interp::SubInterpreterWorker::build_sky_response): grew
  70.5 MiB over 204.356 s (pid 951496)
  Potential leak at src/interp.rs:1449 (pyreframework_engine::interp::SubInterpreterWorker::call_handler): grew 58.2 MiB
  over 202.887 s (pid 951496)
  Potential leak at src/interp.rs:505 (pyreframework_engine::interp::py_str_dict): grew 43.4 MiB over 204.356 s (pid
  951496)
  (6 more growing location(s) not shown (pid 951496))
preflight advisory reports: <capture>
```

### How MemSage points to the problem

The `run` report names the accumulating object type, `_PyreResponse`, and says these responses are not
held by anything: they are at reference count zero, waiting for a deferred deallocation that does not
run. It adds that the worker threads' thread-state stack bounds do not match their real stacks, and
suggests checking how thread states are bound to worker threads. Those facts together point at how the
workers attach to Python, a thread state bound to the wrong OS thread, rather than at a missing
`Py_DECREF`. The fix is to create a thread state on each worker thread, as upstream `fc45a7f9` does.
`preflight` instead points at the engine lines that allocate the growing memory, which shows that the
per-request Python objects are what accumulates but not why.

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

One run of the bug per mode, with the default load (500,000 requests).

| | `run` | `preflight` |
|---|---|---|
| MemSage build | `d4180002` (2026-11-25) | `09b2623d` (2026-11-27) |
| Python | CPython 3.14.4 | CPython 3.14.4 |
| Libraries | Pyronova at `caffab79`, built with Rust 1.93.1 | same |
| Hardware | x86_64 Linux, CPU service | same |

For `preflight`, the case's service RSS limit and exit wait were raised by hand to 4,000 MiB and 600 s:
the service reached 2,037 MiB and took 80 s to exit while the capture was written.

### What MemSage reported on the bug

- `run` (`d4180002`): `POTENTIAL MEMORY LEAK DETECTED (3 suspects)`, including `_PyreResponse`, with
  the deferred-queue evidence (objects repeatedly observed at refcount zero awaiting deferred
  deallocation) and the stack-bound evidence (worker thread-state C stack bounds that do not match
  their actual stacks).
- `preflight` (`09b2623d`): `POTENTIAL LEAK` at `src/interp.rs:1486` (`call_handler`), 217.9 MiB,
  `:484` (`py_str`), 111.8 MiB, `:1089` (`build_sky_response`), 65.1 MiB, and two more lines of the
  same file.

### How MemSage points to the problem

The `run` report names the accumulating object type, `_PyreResponse`, and says these responses are not
held by anything: they are at reference count zero, waiting for a deferred deallocation that does not
run. It adds that the worker threads' thread-state stack bounds do not match their real stacks. Those
two facts together point at how the workers attach to Python, a thread state bound to the wrong OS
thread, rather than at a missing `Py_DECREF`. The fix is to create a thread state on each worker
thread, as upstream `fc45a7f9` does. `preflight` instead points at the engine lines that allocate the
growing memory.

### Control

Not rerun on the 2026-11-25/27 builds. On 2026-11-13, with an earlier MemSage build (a development
build with 30 s growth windows), the fixed service under `memsage run` reported `NO LEAK DETECTED` with
0 growth windows, and its response counts stayed at 0.

### What the report does and does not say

- `run` names the object type, the deferred-queue state and the thread-state mismatch; it does not
  name a holder that keeps the responses.
- `preflight` names the engine lines that allocate the growing memory, not the deferred queue or the
  thread state.

### Verification record

| Date | Build | Run | Outcome |
|---|---|---|---|
| 2026-10-06 | none | bug baseline | responses 10,001 -> 110,017 |
| 2026-11-13 | development build | `run`, bug x1, fixed x1 | bug 3 suspects incl. `_PyreResponse`; fixed `NO LEAK DETECTED` |
| 2026-11-25 | `d4180002` | `run`, bug x1 | `POTENTIAL MEMORY LEAK DETECTED (3 suspects)` |
| 2026-11-27 | `09b2623d` | `preflight`, bug x1 | `POTENTIAL LEAK` at `interp.rs:1486`, 217.9 MiB, and four more lines |

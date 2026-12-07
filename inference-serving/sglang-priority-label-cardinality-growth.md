# SGLang: every new request priority adds a Prometheus label set

[← inference-serving](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Inference servers |
| Application | SGLang 0.5.15.post1 (as run), PyTorch 2.11.0+cu130; v0.5.23 still adds every priority to `_known_priorities` |
| Upstream report | [sgl-project/sglang#20814](https://github.com/sgl-project/sglang/issues/20814) (closed as inactive, no fix merged) |
| Fix / control | Proposed [PR #20828](https://github.com/sgl-project/sglang/pull/20828) (closed without merging, 2026-08-24). No control was run |
| MemSage status | Reported |

### Summary

With `--enable-priority-scheduling`, SGLang's metrics collector uses each
request's raw `priority` integer as a Prometheus label, and the priority has no
bound. Every distinct value creates a new label set and enters
`_known_priorities`, a set that is never trimmed, so host memory grows with the
number of distinct priorities rather than with load. The upstream report also
calls it a DoS: the scheduler's synchronous metrics loop iterates an ever
larger set, delaying CUDA kernel launches. In the run recorded here, 6,985
requests with a new priority each went with 725.1 MiB of growth in the
server's root process, as measured by MemSage.

### Root cause

In `observability/metrics_collector.py`, every priority seen is added to
`_known_priorities` and used as a label value. In Prometheus multiprocess mode
each new label set writes new keys to the shared mmap file and indexes them in
`MmapedDict._positions` (`prometheus_client/mmap_dict.py`), which never
shrinks. Nothing bounds or buckets the priority value (whether priorities are
range-checked elsewhere was not checked). PR #20828 proposed bounding it.

### Reproduction

- SGLang 0.5.15.post1, Qwen2.5-0.5B, metrics and priority scheduling enabled,
  on one RTX PRO 4500 Blackwell (32 GB), PyTorch 2.11.0+cu130.
- Workload: 6,985 one-token requests over 528 s, each with a new priority.
- Only the buggy program was run, and only under `memsage preflight`; no run
  without MemSage and no fixed control are recorded.

### Measured impact

No measurement without MemSage is recorded. Under `memsage preflight`
(2026-11-29):

| | Bug (SGLang 0.5.15.post1) |
|---|---|
| Requests (each a new priority) | 6,985 over 528 s |
| Root-process growth reported by MemSage | 725.1 MiB over 422.5 s |
| Python caller of the growing site | `prometheus_client/mmap_dict.py:104 (_init_value)` |

### Limitations

- One run, of the buggy program only; PR #20828 was not applied or run.
- The growth figure is MemSage's, not an independent RSS measurement.
- The scheduler-delay (DoS) part of the report was not measured.

## Part 2: MemSage report

### Verdict

**Reported.** Plain `memsage preflight` reports `POTENTIAL LEAK` in the server's
root process (HTTP server and tokenizer manager): 725.1 MiB grown over 422.5 s
at a uvloop call frame, whose Python caller in the capture's growth record is
`prometheus_client/mmap_dict.py:104 (_init_value)`, the Prometheus
multiprocess storage that each new label set extends. No holder is named.

### How it was run

`memsage preflight --seconds 600` (without `--torch`) around the SGLang server,
buggy program only, one launch on 2026-11-29. The workload sent 6,985
one-token requests over 528 s, each with a new priority.

| | |
|---|---|
| PyTorch | 2.11.0+cu130 |
| SGLang | 0.5.15.post1, priority scheduling and metrics enabled |
| Model | Qwen2.5-0.5B |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### memsage run report

Not run for this case.

### memsage preflight report

`memsage preflight --seconds 600`, 2026-11-29: everything
MemSage printed after the server's own log lines.

```text
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
preflight: POTENTIAL LEAK
  Potential leak at uvloop/loop.c:205020 (__Pyx_PyObject_Call): grew 725.1 MiB over 422.548 s (pid 532435)
  Potential leak at uvloop/loop.c:208985 (__Pyx__PyNumber_Subtract_object_object): grew 73.9 KiB over 522.212 s (pid 532435)
preflight advisory reports: <output>
capture: 1 + 3 processes, 1609.7 MiB peak (root), incomplete; stopped at --seconds 600
/dev/shm: 2 file(s), 0.0 MiB, appeared during this run and remain after it exited; no mapper found among the processes that could be read (104 could not be read)
  /dev/shm/sglang_loads_dbe593c50796_77771030.shm  0.0 MiB  owner uid 1001 (the target's)
  /dev/shm/sem.mp-t4ekqhyf  0.0 MiB  owner uid 1001 (the target's)
```

No `memsage report` rendering of this output was kept. The Python caller is in
the capture's native-growth record (`native_growth.json`), trimmed to the
725.1 MiB site:

```json
{
 "kind": "native",
 "frame": {
  "file": "uvloop/loop.c",
  "function": "__Pyx_PyObject_Call",
  "line": 205020
 },
 "python_frame": {
  "file": "prometheus_client/mmap_dict.py",
  "function": "_init_value",
  "line": 104
 },
 "growth_bytes": 760297453,
 "seconds": 422.548,
 "live_bytes_end": 1618247196,
 "allocations": 12347267
}
```

Key lines:

- `Potential leak at uvloop/loop.c:205020 (__Pyx_PyObject_Call): grew 725.1 MiB over 422.548 s (pid 532435)`: pid 532435 is the root process (HTTP server and tokenizer manager).
- `"python_frame"`: `prometheus_client/mmap_dict.py`, `_init_value`, line 104: Prometheus's mmap-backed multiprocess metric storage is what grows.
- `"live_bytes_end": 1618247196` in 12,347,267 allocations: about 1.5 GiB live at the end.
- The second line (`__Pyx__PyNumber_Subtract_object_object`, 73.9 KiB) and the two small `/dev/shm` files are not this bug.

### memsage preflight report: rerun on main, 2026-12-06

`memsage preflight --seconds 600` on the bug through the case's `run_bug.sh`, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-06. **This run did not report the bug.** All 7,000 requests finished in about 200 s, against about 529 s in the run above. The root process grew to 1.6 GiB and never freed it, but the growth stopped early in the 600 s window, and MemSage judged it `no_growth`. The process table:

```text
captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
   1434301  1434300 root      1.6 GiB    1.6 GiB  complete  -m --model-path <path>
   1434391  1434301 exec     97.5 KiB   37.2 KiB  complete  -c
   1434392  1434301 exec      2.2 GiB    1.2 GiB  complete  -c --multiprocessing-fork
   1434393  1434301 exec    132.5 MiB   64.7 MiB  complete  -c --multiprocessing-fork
```

### How MemSage points to the problem

A user sees a `POTENTIAL LEAK` of 725.1 MiB in the root process (HTTP server and tokenizer manager) whose Python caller is `prometheus_client/mmap_dict.py:104 (_init_value)`. That names Prometheus metric storage as what grows, which in multiprocess mode grows with each new label set. The user then looks for an unbounded label value and finds the request priority used as a label (and `_known_priorities`), which the unmerged PR #20828 addresses. No holder is named, so the step from metric storage to the priority label is the user's.

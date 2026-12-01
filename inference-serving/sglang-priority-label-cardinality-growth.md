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
root process (HTTP server and tokenizer manager): 725.1 MiB grown over 422.5 s,
with the Python caller `prometheus_client/mmap_dict.py:104 (_init_value)`, the
Prometheus multiprocess storage that each new label set extends. No holder is
named, and no control was run.

### How it was run

`memsage preflight` (without `--torch`) around the SGLang server, buggy
program only, one launch on 2026-11-29. The workload sent 6,985 one-token
requests over 528 s, each with a new priority. `memsage run` was not run.

| | |
|---|---|
| MemSage build | `3869a5e0` |
| PyTorch | 2.11.0+cu130 |
| SGLang | 0.5.15.post1, priority scheduling and metrics enabled |
| Model | Qwen2.5-0.5B |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### What MemSage reported on the bug

- `POTENTIAL LEAK` at `uvloop/loop.c:205020 (__Pyx_PyObject_Call)`, 725.1 MiB
  grown over 422.5 s in the root process (HTTP server and tokenizer manager).
- Python caller: `prometheus_client/mmap_dict.py:104 (_init_value)`.
- No holder named.

### How MemSage points to the problem

A user sees a `POTENTIAL LEAK` of 725.1 MiB in the root process (HTTP server and tokenizer manager) whose Python caller is `prometheus_client/mmap_dict.py:104 (_init_value)`. That names Prometheus metric storage as what grows, which in multiprocess mode grows with each new label set. The user then looks for an unbounded label value and finds the request priority used as a label (and `_known_priorities`), which the unmerged PR #20828 addresses. No holder is named, so the step from metric storage to the priority label is the user's.

### Control

Not run. PR #20828 is unmerged and was not applied.

### What the report does and does not say

- The native site (a uvloop call frame) is generic; the useful part is the
  Python caller, which places the growth in Prometheus's mmap-backed metric
  storage.
- It does not name `_known_priorities` or the priority label, and no holder
  is named.
- It does not report the scheduler-side cost of iterating the growing set.

### Verification record

| Date | MemSage build | Mode | Launches | Outcome |
|---|---|---|---:|---|
| 2026-11-29 | `3869a5e0` | `preflight` | 1 (bug) | `POTENTIAL LEAK`, 725.1 MiB, caller `mmap_dict.py:104 (_init_value)` |

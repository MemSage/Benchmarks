# SGLang: parameter offload never releases its POSIX shared memory

[← inference-serving](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Inference servers |
| Application | SGLang 0.5.21 (v0.5.23 still has the bug), PyTorch 2.13.0+cu130 |
| Upstream report | [sgl-project/sglang#30428](https://github.com/sgl-project/sglang/issues/30428) (closed as inactive, no fix merged) |
| Fix / control | [PR #30429](https://github.com/sgl-project/sglang/pull/30429) (closed without merging, 2026-10-26): `HostSharedMemoryManager.dispose()`, called from `Scheduler.release_host_resources()`, applied to 0.5.21 |
| MemSage status | Reported |

### Summary

In parameter-offload mode, SGLang's `HostSharedMemoryManager` creates POSIX
shared-memory segments in `/dev/shm` and registers them with
`cudaHostRegister`, but has no routine to close, unlink or unregister them.
After a SIGTERM to the server, the buggy build leaves its 12 segments (99.75
MiB) in `/dev/shm`; with PR #30429 none are left. A file left in `/dev/shm`
keeps its tmpfs memory until it is removed, and each launch uses new names, so
restarts would add a new set each time (no accumulation run was made).

### Root cause

`utils/host_shared_memory.py` (still in v0.5.23) creates each segment with
`multiprocessing.shared_memory.SharedMemory(create=True)`, registers it with
`cudaHostRegister`, and has only a `# TODO handle dispose`. Whether segments
stay therefore depends on `multiprocessing`'s resource tracker unlinking them
when the processes exit. On SIGTERM the scheduler's `finally` runs
`release_host_resources` (where the fix disposes of the segments; the bug does
nothing), then SGLang calls `kill_process_tree(include_parent=False)` to end
the remaining children; in these runs the resource tracker was in that tree
and did not unlink the segments (why was not investigated).

While the server runs, bug and fix hold the same segments; parameter offload
needs that memory, so holding it is not itself the bug. A SIGKILL skips the
`finally` in both versions. They differ only on a graceful scheduler exit.

### Reproduction

- SGLang 0.5.21, Python 3.12, Qwen2.5-0.5B-Instruct, `--offload-mode shm_cpu
  --offload-group-size 2 --offload-num-in-group 1`, `--mem-fraction-static
  0.15`, triton attention, no CUDA graphs.
- A small case patch makes parameter offload run on one GPU with this model
  (upstream Qwen2 passes no offloader arguments, so it offloads each layer's
  `down_proj` weight; `dp_rank` `None` is read as 0; the offloader's rendezvous
  directory follows `TMPDIR`). Both arms carry it.
- Workload: start the server, serve one request, SIGTERM to `launch_server`,
  wait for exit, count the `sglang-run-*` segments left in `/dev/shm`.
- Arms: bug and fixed (PR #30429). Hardware: one RTX PRO 4500 Blackwell (32 GB).

### Measured impact

Recorded 2026-11-28, without MemSage, one run per arm.

| Arm | Segments while serving | Left after SIGTERM |
|---|---|---|
| Bug | 12 (99.75 MiB) | 12 (99.75 MiB) |
| Fixed (PR #30429) | 12 (99.75 MiB) | 0 |

### Limitations

- One run per arm; no restart/accumulation run.
- Why the resource tracker does not unlink the segments was not investigated.
- The case patch is needed to exercise parameter offload with a small model on one GPU.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight`'s `/dev/shm` check lists the files that
appeared during the run and remain after it exited: 13 files, 99.8 MiB, named
`sglang-run-*` and owned by the target's user; 12 of them are this bug's
segments (99.75 MiB by the workload's own count). It is a report line, not a
leak verdict.

### How it was run

`memsage preflight --seconds 240` wrapped `-m sglang.launch_server` in the
case's bug arm; the SIGTERM went to the `launch_server` process under the
wrapper. 2026-11-29, MemSage build `3869a5e0`, one launch.

| | |
|---|---|
| MemSage build | `3869a5e0` |
| Python | 3.12 |
| PyTorch | 2.13.0+cu130 |
| SGLang | 0.5.21 + case patch, `--offload-mode shm_cpu` |
| Model | Qwen2.5-0.5B-Instruct |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### memsage run report

Not run for this case.

### memsage preflight report

`memsage preflight --seconds 240` on build `3869a5e0`, 2026-11-29: everything
MemSage printed after the server's own log lines. This launch printed no
`preflight:` verdict line; the report is the capture line and the `/dev/shm`
check.

```text
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
capture: 1 + 3 processes, 132.5 MiB peak (root), incomplete
/dev/shm: 13 file(s), 99.8 MiB, appeared during this run and remain after it exited; no mapper found among the processes that could be read (104 could not be read)
  /dev/shm/sglang-run-1795968781.052633-58771433_op12  8.3 MiB  owner uid 1001 (the target's)
  /dev/shm/sglang-run-1795968781.052633-58771433_op11  8.3 MiB  owner uid 1001 (the target's)
  /dev/shm/sglang-run-1795968781.052633-58771433_op10  8.3 MiB  owner uid 1001 (the target's)
  /dev/shm/sglang-run-1795968781.052633-58771433_op9  8.3 MiB  owner uid 1001 (the target's)
  /dev/shm/sglang-run-1795968781.052633-58771433_op8  8.3 MiB  owner uid 1001 (the target's)
  /dev/shm/sglang-run-1795968781.052633-58771433_op7  8.3 MiB  owner uid 1001 (the target's)
  /dev/shm/sglang-run-1795968781.052633-58771433_op6  8.3 MiB  owner uid 1001 (the target's)
  /dev/shm/sglang-run-1795968781.052633-58771433_op5  8.3 MiB  owner uid 1001 (the target's)
  /dev/shm/sglang-run-1795968781.052633-58771433_op4  8.3 MiB  owner uid 1001 (the target's)
  /dev/shm/sglang-run-1795968781.052633-58771433_op3  8.3 MiB  owner uid 1001 (the target's)
  ... and 3 more
```

Key lines:

- `/dev/shm: 13 file(s), 99.8 MiB, appeared during this run and remain after it exited`: memory left behind after the server exited.
- `/dev/shm/sglang-run-..._op12  8.3 MiB  owner uid 1001 (the target's)` and the lines like it: SGLang's parameter-offload segments, one per offloaded op; the workload counted 12 of them (99.75 MiB) after the SIGTERM.
- `no mapper found among the processes that could be read`: no process still maps them, so nothing will unlink them.
- `... and 3 more`: two more `sglang-run-*` segments and a 16 KiB `sglang_loads_*.shm` file, another SGLang file not tied to parameter offload.

### How MemSage points to the problem

A user sees a report line listing the `/dev/shm` files that appeared during the run and remain after it exited: 13 files, 99.8 MiB, named `sglang-run-*`, owned by the target's user. The names and sizes point to SGLang's parameter-offload segments, so the user looks for where `HostSharedMemoryManager` closes and unlinks them and finds no dispose path. The fix is to add one and call it on scheduler exit, as the unmerged PR #30429 does. The report does not say which code created the files.

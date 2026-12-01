# PyTorch `torch.save`: every saved storage stays alive in a reference cycle

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | PyTorch 2.9.1+cpu (`torch/serialization.py`, as in tag v2.9.1); the bug is in 2.6-2.9.1 |
| Upstream report | [pytorch/pytorch#149846](https://github.com/pytorch/pytorch/issues/149846); fixed |
| Fix / control | [PR #165204](https://github.com/pytorch/pytorch/pull/165204) (commit `173bcda436e9`), first released in 2.10.0. The control is the same 2.9.1 wheel with that commit's `torch/serialization.py` hunks applied, so the fix is the only difference |
| MemSage status | Reported |

### Summary

`torch.save` defines a pickler class inside the function. The class is part of a reference cycle,
and through a method closure it reaches the dict of every storage being saved, so each saved storage
stays alive until the cyclic garbage collector runs. With default GC thresholds that can take a long
time. In the reproduction (30 saves of a fresh 64 MiB tensor), all 30 storages were still alive at
the end and RSS was up to 1,920.3 MiB above the start; with the fix none survived (0.1 MiB).

### Root cause

In torch 2.6-2.9.1, `torch.serialization._save` (and `_legacy_save`) contains:

```python
def persistent_id(obj):                     # closes over id_map, serialized_storages, storage_dtypes
    ...
class PyTorchPickler(pickle_module.Pickler):
    def persistent_id(self, obj):
        return persistent_id(obj)           # the method's closure cell holds the function above
```

A class is always in a cycle (`type -> __dict__ -> getset_descriptor -> type`). The chain
class -> method -> cell -> `persistent_id` -> `serialized_storages` therefore keeps every saved
storage alive until a collection of the generation that holds the class. The fix adds
`del persistent_id` after pickling, which empties the cell.

### Reproduction

- 30 iterations of: a fresh 64 MiB float32 `torch.randn`; `torch.save({'a': 1, 'b': 2, 'c': mem}, f)`
  to `/dev/null`; `del`; sleep 1 s. Automatic GC at its defaults (thresholds 2000, 10, 0), no
  explicit `gc.collect()`. A weakref per storage counts survivors.
- Also: the upstream regression test body (refcount of a storage before and after one save).
- Hardware and runtime: CPU only; CPython 3.14.4;
  torch 2.9.1+cpu.

### Measured impact

Without MemSage (2026-10-20), 3 runs per variant, identical:

| | Bug | Fixed |
|---|---|---|
| Storages alive, first -> last iteration | 1 -> 30 | 0 -> 0 |
| Max RSS excess | 1,920.3 MiB | 0.1 MiB |
| Refcount change per save (upstream test) | +1 | 0 |
| Upstream test body | fails (`AssertionError: 1 != 2`) | passes |
| Automatic collections during the run | 1 (generation 1, collected 0) | 1 (generation 1, collected 0) |
| One explicit `gc.collect()` (diagnostic) | 640 MiB reclaimed, 10 alive -> 0 | nothing to reclaim |

### Limitations

- The control is 2.9.1 with the fix patched in, not 2.10.0.
- One host, CPU only.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight` reported a `POTENTIAL LEAK` at the line that allocates the saved
tensors, 1,856.0 MiB held only through reference cycles, and showed the path from the cycle of
`_save.<locals>.PyTorchPickler` to that memory. `memsage run` reported `POTENTIAL MEMORY LEAK DETECTED`
with one suspect, the growing site at the same line.

### How it was run

One run of the bug per mode, 2026-11-26 and 2026-11-27.

| | `run` | `preflight` |
|---|---|---|
| MemSage build | `743b5167` (2026-11-26) | captured with `b90b17cc` (2026-11-27); the report was rendered with a development build that adds the cycle path |
| Python | CPython 3.14.4 | CPython 3.14.4 |
| PyTorch | 2.9.1+cpu | 2.9.1+cpu |
| Hardware | CPU only | CPU only |

### What MemSage reported on the bug

- `preflight`: `POTENTIAL LEAK` at `workload.py:57` (the `torch.randn` that creates each saved
  tensor), 1,856.0 MiB held only through reference cycles, with the path from
  `_save.<locals>.PyTorchPickler`'s cycle to the memory.
- `run` (`743b5167`): `POTENTIAL MEMORY LEAK DETECTED (1 suspect)`, the growing site `main`
  (`workload.py:57`).
- Earlier, on 2026-11-13 (a build of that date), `preflight` reported "cycle-retained memory": a
  forced collection reclaimed 704.0 MiB in 11 objects allocated at `workload.py:57` (of 770 MiB peak
  excess), and "cycle-pinned releases": 18 buffers from that line released by the collector, not at
  refcount zero.

### How MemSage points to the problem

The report says the memory is held only through reference cycles, which means it is garbage that
waits for the cyclic collector rather than data the program still uses. The cycle path names the
owner: a class defined inside `torch.serialization._save`, `PyTorchPickler`. Following that path
shows the class's method closure holding `persistent_id`, which holds the saved storages. The fix is
to break the reference from the closure after pickling (`del persistent_id`, PR #165204), or, as a
workaround, to call `gc.collect()` after saving.

### Control

Not rerun on the 2026-11-26/27 builds. On 2026-11-13 (a build of that date), the fixed variant had no
cycle-retained or cycle-pinned site under `preflight`, and `run` reported `NO LEAK DETECTED`.

### What the report does and does not say

- It separates cycle-held memory from live memory and names the class whose cycle holds it.
- The allocation site is the caller's line, not `torch.save`; the PyTorch code appears only in the
  cycle path.
- `run` alone names the growing line but not the cycle.

### Verification record

| Date | Build | Run | Outcome |
|---|---|---|---|
| 2026-10-20 | none | bug x3, fixed x3 | reproduced 3/3; fixed clean 3/3 |
| 2026-11-13 | build of that date | `preflight` and `run`, bug x1, fixed x1 | bug: cycle-retained 704.0 MiB at `workload.py:57`; fixed: no site, `NO LEAK DETECTED` |
| 2026-11-26 | `743b5167` | `run`, bug x1 | `POTENTIAL MEMORY LEAK DETECTED (1 suspect)` |
| 2026-11-27 | `b90b17cc` + development rendering | `preflight`, bug x1 | `POTENTIAL LEAK`, 1,856.0 MiB held by cycles, path from `PyTorchPickler` |

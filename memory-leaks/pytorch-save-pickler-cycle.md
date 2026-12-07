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
with one suspect, the growing site at the same line, and named that line as the stack holding
1,920.0 MiB in big blocks at the end.

### How it was run

One run of the bug per mode, plain (host-memory) modes: `run` on 2026-11-30, `preflight` on
2026-11-27.

| | `run --no-live` | `preflight` |
|---|---|---|
| MemSage build | captured with a development build of 2026-11-29; the report was rendered on 2026-12-04 with a development build of that day | captured 2026-11-27; the report was rendered with a development build of the same day that adds the cycle path |
| Python | CPython 3.14.4 | CPython 3.14.4 |
| PyTorch | 2.9.1+cpu | 2.9.1+cpu |
| Hardware | CPU only | CPU only |

### memsage run report

`memsage run --no-live`, 2026-11-30, rendered on 2026-12-04 with `memsage report`. The program
exited with status 0.

```text
memsage · run · overhead not measured   collector 12.2 ms CPU/s, peak RSS 37.2 MiB
────────────────────────────────────────────────────────────────────────────

CPU MEMORY
  host peak       2,228.2 MiB       highest sampled cgroup usage across the run (every process in it); latest cgroup
                                    /user.slice/user-1001.slice/user@1001.service/app.slice/
                                    run-ra6d7f6ebef7541c98f145a01e5c43fbf.scope, now 157.0 MiB; least headroom 40,803.0
                                    MiB at
                                    /user.slice/user-1001.slice/user@1001.service/app.slice/
                                    run-ra6d7f6ebef7541c98f145a01e5c43fbf.scope
  host forecast   99.0 MiB/s        cgroup
                                    /user.slice/user-1001.slice/user@1001.service/app.slice/
                                    run-ra6d7f6ebef7541c98f145a01e5c43fbf.scope rising toward its 40,960.0 MiB limit;
                                    about 408 s left when warned; a forecast, not an OOM
  process peak    2,142.4 MiB       the root process's own highest resident memory (the kernel's high-water mark, VmHWM)
  peak sampled    2,133.4 MiB       highest RSS sampled at an allocation or a big block's free, 9.0 MiB below the
                                    high-water mark; running then: _encoded_chunks (_bootstrap/_memsage_engine.py:428) ←
                                    …
  big at peak     1,920.0 MiB       blocks of 16.0 MiB or more live at the sampled peak: 1,920.0 MiB at main
                                    (pytorch-save-pickler-cycle/workload.py:57) ← …
  big allocations 1,920.0 MiB       30 blocks of 16.0 MiB or more, by Python stack: 1,920.0 MiB in 30 at main
                                    (pytorch-save-pickler-cycle/workload.py:57) ← …

EVIDENCE  observed
  peak site       main (pytorch-save-pickler-cycle/workload.py:57) ← …
                  192.0 MiB         the root process's sampled peak, 2,133.4 MiB, held 3 blocks of about 64.0 MiB
                                    together, 3 of them from here; this stack held 1,920.0 MiB in big blocks at the end
                                    blocks of about the same size were live together, possibly the same data held more
                                    than once (a read, a decode and a parse can each keep a copy); review

WINDOWS
  windows         7 opened          none deferred
  results         7 retained        0 evicted
  window 1        host_high_water   sites ok
  window 2        host_high_water   sites ok
  window 3        host_high_water   sites ok
  window 4        host_high_water   sites ok
  window 5        host_high_water   sites ok
  window 6        host_high_water   sites ok
  window 7        host_growth       interrupted: exit; sites ok
  window 7 site 1 832.0 MiB         main
                                    (workload.py:57)
                                    <- <module>
                                    (
                                    workload.py:114); native: c10::alloc_cpum in libc10.so <-
                                    c10::DefaultCPUAllocator::allocatem in libc10.so <-
                                    c10::StorageImpl::StorageImpl(c10::StorageImpl::use_byte_size_t, c10::SymInt const&,
                                    c10::Allocator*, bool) in libtorch_cpu.so <- at::TensorBase
                                    at::detail::_empty_generic<long>(c10::ArrayRef<long>, c10::Allocator*,
                                    c10::DispatchKeySet, c10::ScalarType, std::optional<c10::MemoryFormat>) in
                                    libtorch_cpu.so
  window 7 site 2 0.017 MiB         _save
                                    (
                                    torch/serialization.py:1208) <- save
                                    (
                                    torch/serialization.py:967)
  window 7 site 3 0.013 MiB         _save
                                    (
                                    torch/serialization.py:1208) <- save
                                    (
                                    torch/serialization.py:967)
  window 7 site 4 0.0044 MiB        finalize._select_for_exit
                                    (runtime/
                                    cpython-3.14.4/lib/python3.14/weakref.py:537) <- finalize._exitfunc
                                    (runtime/
                                    cpython-3.14.4/lib/python3.14/weakref.py:556)
  window 7 site 5 0.0021 MiB        _save.<locals>.PyTorchPickler
                                    (
                                    torch/serialization.py:1209) <- _save
                                    (
                                    torch/serialization.py:1208)

PROCESSES
  root            pid 25410         ended, exit 0
  joined          0 processes       no other Python process joined

NEXT
  → inspect the host and process detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  ⚠  POTENTIAL MEMORY LEAK DETECTED (1 suspect)                     ║
║     Evidence: potential leak at main (workload.py:57)              ║
╚════════════════════════════════════════════════════════════════════╝
Suspect #1  [GROWING SITE]  main (workload.py:57)
  Evidence      : potential leak at main (workload.py:57); in 7 growth windows
  Window 1      : 64.0 MiB not freed of 64.0 MiB allocated; retention not
                  measured (cut: deadline)
  Window 2      : 64.0 MiB not freed of 64.0 MiB allocated; retention not
                  measured (cut: deadline)
  Window 3      : 64.0 MiB not freed of 64.0 MiB allocated; 100% of its
                  first-half bytes kept (cut: deadline)
  Window 4      : 64.0 MiB not freed of 64.0 MiB allocated; 100% of its
                  first-half bytes kept (cut: deadline)
  Window 5      : 64.0 MiB not freed of 64.0 MiB allocated; 100% of its
                  first-half bytes kept (cut: deadline)
  Window 6      : 64.0 MiB not freed of 64.0 MiB allocated; retention not
                  measured (cut: deadline)
  Window 7      : 832.0 MiB not freed of 832.0 MiB allocated; 100% of its
                  first-half bytes kept
  Native stack  : c10::alloc_cpum in libc10.so <-
                  c10::DefaultCPUAllocator::allocatem in libc10.so <- c10::Stora
                  geImpl::StorageImpl(c10::StorageImpl::use_byte_size_t,
                  c10::SymInt const&, c10::Allocator*, bool) in libtorch_cpu.so
                  <- at::TensorBase
                  at::detail::_empty_generic<long>(c10::ArrayRef<long>,
                  c10::Allocator*, c10::DispatchKeySet, c10::ScalarType,
                  std::optional<c10::MemoryFormat>) in libtorch_cpu.so (largest
                  allocation)
Status: POTENTIAL MEMORY LEAK DETECTED (1 suspect)
```

Key lines:

- `Suspect #1 [GROWING SITE] main (workload.py:57)`, `in 7 growth windows`: the `torch.randn` that
  creates each saved tensor.
- `Window 7 : 832.0 MiB not freed of 832.0 MiB allocated`: none of the saved tensors' memory is
  freed during the window.
- `big allocations 1,920.0 MiB 30 blocks of 16.0 MiB or more, by Python stack: 1,920.0 MiB in 30 at
  main (pytorch-save-pickler-cycle/workload.py:57)` and `peak site ... this stack held 1,920.0 MiB in
  big blocks at the end`: all 30 saved 64 MiB tensors were still alive when the program ended. The
  peak site's remark that same-size blocks may be the same data held more than once does not apply
  here: each block is a different tensor.
- `window 7 site 2 0.017 MiB _save ... torch/serialization.py:1208) <- save`: small allocations in
  `torch.save` itself survive too.

### memsage preflight report

`memsage preflight` captured, 2026-11-27; the text below was rendered from that
capture with `memsage report` on a development build of the same day that adds the cycle path.

```text
preflight: POTENTIAL LEAK
  Potential leak at workload.py:57 in main: grew 768.0 MiB over 23.766 s; 1,856.0 MiB held only through reference cycles (1,152.0 MiB in 18 block(s) freed by the garbage collector during the run, not at refcount zero; 704.0 MiB in 11 object(s) reclaimed by a forced collection at exit) (pid 55843)
    path from the cycle to the memory (class _save.<locals>.PyTorchPickler, in a cycle of 4 objects):
      .persistent_id → function _save.<locals>.PyTorchPickler.persistent_id (serialization.py:1209)   [every path]
      closure 'persistent_id' → function _save.<locals>.persistent_id (serialization.py:1159)   [every path]
      closure 'serialized_storages' → dict   [every path]
      ['0'] → UntypedStorage   [every path]
    every path from a cycle to this memory goes through the references marked [every path]; without one of them it is freed at refcount zero

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
     55843    55842 root    770.1 MiB   64.2 MiB  complete  <case>/pytorch-save-p...

analyses of pid 55843 (root):
=== MemSage cycle-retained memory ===
a forced collection reclaimed 704.0 MiB across 11 tracked objects - memory the program was holding only through reference cycles
#1    704.0 MiB in 11 objects  allocated at workload.py:57 in main <- workload.py:114 in <module>
   path from the cycle to the memory (class _save.<locals>.PyTorchPickler, in a cycle of 4 objects):
     .persistent_id → function _save.<locals>.PyTorchPickler.persistent_id (serialization.py:1209)   [every path]
     closure 'persistent_id' → function _save.<locals>.persistent_id (serialization.py:1159)   [every path]
     closure 'serialized_storages' → dict   [every path]
     ['0'] → UntypedStorage   [every path]
   every path from a cycle to this memory goes through the references marked [every path]; without one of them it is freed at refcount zero
   cycle shape: tuple -> cell (x102), cell -> dict (x34), function -> tuple (x28)
   (break one of these edges - a weakref, or clearing the back-reference when done)

=== MemSage cycle-pinned releases ===
(released BY a collection rather than at refcount zero -
 measured at the instant of death, not inferred afterwards)
#1 allocated at workload.py:57 in main <- workload.py:114 in <module>  (native buffer)
   [released by the garbage collector] 18 occurrences, 1152.0 MiB total - freed when a collection ran, not at refcount zero, so a reference cycle was holding them
   no probe landed on these before they were released, so the delay is not quantified (their being cycle-released is still measured, not inferred)
   suggestion: break the cycle (a weakref, or clearing the back-reference when done) so the buffer is released at refcount zero instead of waiting for a collection
   path from the cycle to the memory (class _save.<locals>.PyTorchPickler, in a cycle of 4 objects):
     .persistent_id → function _save.<locals>.PyTorchPickler.persistent_id (serialization.py:1209)   [every path]
     closure 'persistent_id' → function _save.<locals>.persistent_id (serialization.py:1159)   [every path]
     closure 'serialized_storages' → dict   [every path]
     ['0'] → UntypedStorage   [every path]
   every path from a cycle to this memory goes through the references marked [every path]; without one of them it is freed at refcount zero

=== MemSage holders ===
Coverage: complete
str  (30 of 30 proven, allocated at common.py:20 in proc_status)
  Holder        : dict -> list[*]
                : dict
list  (11 of 11 proven, allocated at workload.py:89 in main)
  Holder        : dict.persistent_id_freevars -> list[*]
list  (11 of 11 proven, allocated at workload.py:82 in main)
  Holder        : dict.freevars -> list[*]
int  (11 of 11 proven, allocated at workload.py:76 in main)
  Holder        : set -> cell
weakref.ReferenceType  (10 of 10 proven, allocated at workload.py:58 in main)
  Holder        : list[*]
dict  (10 of 10 proven, allocated at workload.py:87 in main)
  Holder        : list[*] -> dict.pending_pickler_classes
  Unexplained   : 2 of 10 sampled object(s) with 1 reference(s) no holder
                  explains
int  (10 of 10 proven, allocated at workload.py:92 in <genexpr>)
  Holder        : dict.held_bytes -> list[*]
Namespace  (1 of 1 proven, allocated at workload.py:87 in main)
  Holder        : none observed
  Unexplained   : 1 of 1 sampled object(s) with 1 reference(s) no holder
                  explains
host-memory analyses of pid 55843 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention; memsage report --verbose

=== MemSage native memory growth (pid 55843) ===
(code locations whose live bytes rose steadily from one third of the
 capture to their highest point; the memory may still be in use)
Potential leak at case/pytorch-save-pickler-cycle/workload.py:57 (main)
  grew 768.0 MiB over 23.766 s; 768.0 MiB live in 12 allocations at its highest point
  tensor data in CPU memory, by the Python line that allocated it
  called from: case/pytorch-save-pickler-cycle/workload.py:114 (<module>)
  held by: not searched; reference cycles held memory allocated at this line (see the cycle-retained memory or cycle-pinned releases above)
```

Key lines:

- `Potential leak at workload.py:57 in main: ... 1,856.0 MiB held only through reference cycles`
  (1,152.0 MiB freed by the garbage collector during the run, 704.0 MiB reclaimed by a forced
  collection at exit): the memory is garbage waiting for the cyclic collector.
- `path from the cycle to the memory (class _save.<locals>.PyTorchPickler, in a cycle of 4 objects)`,
  then `.persistent_id` -> `closure 'persistent_id'` -> `closure 'serialized_storages'` ->
  `UntypedStorage`, every step `[every path]`: the owner and the references to break.
- `suggestion: break the cycle (a weakref, or clearing the back-reference when done)`.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.14.4, PyTorch 2.9.1+cpu, CPU workload. The capture rendered afterwards with `memsage report`.

```text
POTENTIAL LEAK
  Potential leak at workload.py:57 in main: grew 1152.0 MiB over 22.956 s; 1,856.0 MiB held only through reference
  cycles (768.0 MiB in 12 block(s) freed by the garbage collector during the run, not at refcount zero; 1,088.0 MiB in
  17 object(s) reclaimed by a forced collection at exit) (pid 936897)
    path from the cycle to the memory (class _save.<locals>.PyTorchPickler, in a cycle of 4 objects):
      .persistent_id → function _save.<locals>.PyTorchPickler.persistent_id (serialization.py:1209)   [every path]
      closure 'persistent_id' → function _save.<locals>.persistent_id (serialization.py:1159)   [every path]
      closure 'serialized_storages' → dict   [every path]
      ['0'] → UntypedStorage   [every path]
  every path from a cycle to this memory goes through the references marked [every path]; without one of them it is
  freed at refcount zero

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
    936897   936895 root      1.1 GiB   64.2 MiB  complete  leak/pytor...

analyses of pid 936897 (root):
=== MemSage cycle-retained memory ===
a forced collection reclaimed 1088.0 MiB across 17 tracked objects - memory the program was holding only through reference cycles
#1   1088.0 MiB in 17 objects  allocated at workload.py:57 in main <- workload.py:114 in <module>
   path from the cycle to the memory (class _save.<locals>.PyTorchPickler, in a cycle of 4 objects):
     .persistent_id → function _save.<locals>.PyTorchPickler.persistent_id (serialization.py:1209)   [every path]
     closure 'persistent_id' → function _save.<locals>.persistent_id (serialization.py:1159)   [every path]
     closure 'serialized_storages' → dict   [every path]
     ['0'] → UntypedStorage   [every path]
   every path from a cycle to this memory goes through the references marked [every path]; without one of them it is freed at refcount zero
   cycle shape: tuple -> cell (x126), cell -> dict (x52), function -> tuple (x40)
   (break one of these edges - a weakref, or clearing the back-reference when done)

=== MemSage cycle-pinned releases ===
(released BY a collection rather than at refcount zero -
 measured at the instant of death, not inferred afterwards)
#1 allocated at workload.py:57 in main <- workload.py:114 in <module>  (native buffer)
   [released by the garbage collector] 12 occurrences, 768.0 MiB total - freed when a collection ran, not at refcount zero, so a reference cycle was holding them
   no probe landed on these before they were released, so the delay is not quantified (their being cycle-released is still measured, not inferred)
   suggestion: break the cycle (a weakref, or clearing the back-reference when done) so the buffer is released at refcount zero instead of waiting for a collection
   path from the cycle to the memory (class _save.<locals>.PyTorchPickler, in a cycle of 4 objects):
     .persistent_id → function _save.<locals>.PyTorchPickler.persistent_id (serialization.py:1209)   [every path]
     closure 'persistent_id' → function _save.<locals>.persistent_id (serialization.py:1159)   [every path]
     closure 'serialized_storages' → dict   [every path]
     ['0'] → UntypedStorage   [every path]
   every path from a cycle to this memory goes through the references marked [every path]; without one of them it is freed at refcount zero
host-memory analyses of pid 936897 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention, holders, holders; memsage report --verbose

=== MemSage native memory growth (pid 936897) ===
(code locations whose live bytes rose steadily from one third of the
 capture to their highest point; the memory may still be in use)
Potential leak at leak/pytorch-save-pickler-cycle/workload.py:57 (main)
  grew 1152.0 MiB over 22.956 s; 1152.0 MiB live in 18 allocations at its highest point
  tensor data in CPU memory, by the Python line that allocated it
  called from: leak/pytorch-save-pickler-cycle/workload.py:114 (<module>)
  held by: not searched; reference cycles held memory allocated at this line (see the cycle-retained memory or cycle-pinned releases above)
```

### How MemSage points to the problem

The `preflight` report says the memory is held only through reference cycles, which means it is
garbage that waits for the cyclic collector rather than data the program still uses. The cycle path
names the owner: a class defined inside `torch.serialization._save`, `PyTorchPickler`. Following that
path shows the class's method closure holding `persistent_id`, which holds the saved storages. The fix
is to break the reference from the closure after pickling (`del persistent_id`, PR #165204), or, as a
workaround, to call `gc.collect()` after saving. The `run` report alone shows only that the saved
tensors survive.

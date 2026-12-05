# NCCL: every all-reduce in a world-size-1 communicator leaks 160 bytes of host memory

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | NVIDIA NCCL 2.27.3 to 2.29.3 (tested: 2.28.9, torch 2.11.0's own, and 2.29.3), through PyTorch 2.11.0+cu130 `torch.distributed.all_reduce` |
| Upstream report | [NVIDIA/nccl#1944](https://github.com/NVIDIA/nccl/issues/1944), closed 2026-03-21; fixed |
| Fix / control | Fixed in NCCL v2.29.7-1 (`ncclGroupEndInternal` gains `else { delete groupJob; }`, "Free when not needed (single rank case)"). The control is the nvidia-nccl-cu13 2.29.7 wheel |
| MemSage status | Reported |

### Summary

From NCCL 2.27.3 to 2.29.3, `ncclGroupEndInternal` allocates a `ncclGroupJob` for every group call and
frees it only on the multi-rank path. With one rank, every `ncclAllReduce`, and so every
`torch.distributed.all_reduce` on the NCCL backend with `world_size=1`, leaves 160 bytes behind, and
RSS grows for the life of the process. In the reproduction the heap grew about 170 B per call (about
+180 MiB of heap and +220 MiB of RSS per million calls); 2.29.7 is flat.

### Root cause

`ncclGroupEndInternal` (`src/group.cc`) allocates `groupJob` for every group end. It is freed after
the group's work runs, on the path for communicators with more than one rank. A one-rank communicator
skips that path and nothing else frees the job. Each collective outside an explicit group is a group
of its own, so each all-reduce leaks one job. The issue's Valgrind run shows
`800,000 bytes in 5,000 blocks are definitely lost` at `ncclCallocDebug<ncclGroupJob>` in
`ncclGroupEndInternal`.

### Reproduction

- `init_process_group("nccl")` with one rank; 2,000 warm-up `dist.all_reduce` calls on a 16-element
  fp32 tensor on `cuda:0`, then 1,000,000 calls in chunks of 50,000, sampling RSS and glibc's in-use
  heap after each chunk. The slope is fitted over the second half of the samples.
- Arms: torch's own NCCL 2.28.9, NCCL 2.29.3 (bug), NCCL 2.29.7 (fix), all with the same torch; each
  launch checks which NCCL library and version it is bound to.
- For MemSage, the bug arm runs 15,000,000 calls.
- Deviations: the issue's shape in Python; NCCL 2.27.x not run.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.99.02, torch 2.11.0+cu130,
  CPython 3.12.

### Measured impact

Without MemSage (2026-11-22), 3 launches per arm, 9/9 as expected:

| Arm | Heap per call | RSS per call | Heap / RSS over 1M calls |
|---|---|---|---|
| NCCL 2.28.9 (torch's own) | 170.8, 181.9, 171.1 B | 209.9-216.3 B | about +180 / +220 MiB |
| NCCL 2.29.3 (bug) | 166.1, 174.5, 166.6 B | 210.6-214.4 B | about +180 / +220 MiB |
| NCCL 2.29.7 (fix) | -1.5, 12.1, 2.6 B | -0.2-0.2 B | +10-20 / +22 MiB, all early |

About 170 B of heap per call is consistent with the 160 B `calloc` plus glibc's chunk header. At 1M
and 3M calls the bug's RSS keeps rising linearly; the fix levels off after its early growth.

### Limitations

- One host, one torch version, one tensor size.
- 2.29.3 against 2.29.7 is a pair of releases, not one commit; the other changes between them are not
  isolated.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight` reported a `POTENTIAL LEAK` at `group.cc:730`
(`ncclGroupEndInternal`), 327.3 MiB over 135 s: the NCCL function that allocates the leaked job.
`memsage run` reported `POTENTIAL MEMORY LEAK DETECTED (2 suspects)`, the first the growing site
`all_reduce`, allocated without the GIL; its native stack ends in PyTorch's NCCL process group
(`allreduce_impl`, 2 of 2 unwound samples) and does not reach into NCCL.

### How it was run

One run of the bug arm (NCCL 2.29.3) per mode, plain (host-memory) modes, on the case's
`scenario.py`: up to 15,000,000 one-rank `all_reduce` calls in chunks of 50,000. `run` on 2026-11-30
with a development build of 2026-11-29 (all 15,000,000 calls completed, exit status 0; the report was
rendered on 2026-12-04 with a development build of that day), `preflight` on 2026-11-25.

| | `run --no-live` | `preflight` |
|---|---|---|
| Python | CPython 3.12.15 | CPython 3.12 (patch version not recorded) |
| PyTorch | 2.11.0+cu130 | same |
| Libraries | NCCL 2.29.3, loaded with `RTLD_GLOBAL` before torch (`--nccl-lib`) in place of torch's own | NCCL 2.29.3, loaded with `LD_PRELOAD` in place of torch's own |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

### memsage run report

`memsage run --no-live`, 2026-11-30, rendered on 2026-12-04 with `memsage report`.

```text
memsage · torch · overhead not measured   collector 12.4 ms CPU/s, peak RSS 82.3 MiB
────────────────────────────────────────────────────────────────────────────
NOT EVALUATED
CUDA growth not evaluated: no optimizer step, step marker or backward pass was seen

CPU MEMORY
  host peak       4,219.3 MiB       highest resident memory of the training process
  host forecast   216.9 MiB/s       cgroup
                                    /user.slice/user-1001.slice/user@1001.service/app.slice/
                                    run-r08104464e25c4c029b4e1a12a84c2d77.scope rising toward its 40,960.0 MiB limit;
                                    about 185 s left when warned; a forecast, not an OOM
  process peak    4,221.0 MiB       pid 124537's own highest resident memory (the kernel's high-water mark, VmHWM); it
                                    ended without its last result (killed, or its connection lost); read from the record
                                    it left; 486.2 MiB in big blocks were live when it stopped
  peak sampled    4,221.0 MiB       highest RSS sampled at an allocation or a big block's free, 0 MiB below the
                                    high-water mark; running then: destroy_process_group
                                    (torch/distributed/distributed_c10d.py:2319) ← main
                                    (nccl-world1-allreduce-host-leak/scenario.py:174) ← …
  big at peak     517.3 MiB         blocks of 16.0 MiB or more live at the sampled peak: 260.0 MiB at
                                    LiveFacts.attach_cuda (bridge/live_facts.py:2305) ← …; 257.3 MiB at all_reduce
                                    (torch/distributed/distributed_c10d.py:3068) ← main
                                    (nccl-world1-allreduce-host-leak/scenario.py:142) ← …
  big allocations 517.3 MiB         7 blocks of 16.0 MiB or more, by Python stack: 260.0 MiB in 4 at
                                    LiveFacts.attach_cuda (bridge/live_facts.py:2305) ← …; 257.3 MiB in 3 at all_reduce
                                    (torch/distributed/distributed_c10d.py:3068) ← main
                                    (nccl-world1-allreduce-host-leak/scenario.py:142) ← …

GPU MEMORY
  allocator peak  0.0015 MiB        the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   2.0 MiB           allocator-reserved bytes, whole run; not added to allocated
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  7.72e-05 MiB      tracked requested bytes, not in the step peaks; setup 7.72e-05 MiB

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  ⚠  POTENTIAL MEMORY LEAK DETECTED (2 suspects)                    ║
║     Evidence: potential leak at all_reduce                         ║
║               (torch/distributed/distributed_c10d.py:3068)         ║
║               (allocated without the GIL, sampled)                 ║
╚════════════════════════════════════════════════════════════════════╝
Suspect #1  [GROWING SITE]  all_reduce (torch/distributed/distributed_c10d.py:3068) (allocated without the GIL, sampled)
  Evidence      : potential leak at all_reduce
                  (torch/distributed/distributed_c10d.py:3068) (allocated
                  without the GIL, sampled); in 5 growth windows
  Window 3      : about 281.6 MiB not freed of about 7854.9 MiB allocated,
                  estimated from 1126 samples; 3.7% of what these callers
                  allocated is kept at every age (3.6% to 3.8%) (cut: deadline)
  Window 5      : about 220.8 MiB not freed of about 6211.0 MiB allocated,
                  estimated from 883 samples; 3.6% of what these callers
                  allocated is kept at every age (3.2% to 3.8%) (cut: deadline)
  Window 8      : about 7.5 MiB not freed of about 88.0 MiB allocated, estimated
                  from 30 samples; retention not measured (cut: deadline)
  Window 9      : about 162.0 MiB not freed of about 4801.6 MiB allocated,
                  estimated from 648 samples; 3.5% of what these callers
                  allocated is kept at every age (3.3% to 3.8%) (cut: deadline)
  Window 10     : about 132.3 MiB not freed of about 4080.8 MiB allocated,
                  estimated from 529 samples; 3.5% of what these callers
                  allocated is kept at every age (3.1% to 4%)
  Native stack  : c10d::ProcessGroupNCCL::WorkNCCL::WorkNCCL(std::__cxx11::basic
                  _string<char, std::char_traits<char>, std::allocator<char> >,
                  std::__cxx11::basic_string<char, std in libtorch_cuda.so <-
                  c10d::ProcessGroupNCCL::initWork(c10::Device&, int,
                  c10d::OpType, bool, char const*, std::vector<at::Tensor,
                  std::allocator<at::Tensor> > const&, std::vector<at in
                  libtorch_cuda.so <- c10::intrusive_ptr<c10d::Work,
                  c10::detail::intrusive_target_default_null_type<c10d::Work> > 
                  c10d::ProcessGroupNCCL::collective<c10d::ProcessGroupNCCL::all
                  reduc in libtorch_cuda.so <-
                  c10d::ProcessGroupNCCL::allreduce_impl(at::Tensor&, char
                  const*, c10d::AllreduceOptions const&) in libtorch_cuda.so (2
                  of 2 unwound samples)
Suspect #2  [GROWING SITE]  main (scenario.py:161) (allocated without the GIL, sampled)
  Evidence      : potential leak at main (scenario.py:161) (allocated without
                  the GIL, sampled); in 1 growth window
  Window 10     : about 35.9 MiB not freed of about 35.9 MiB allocated,
                  estimated from 56 samples; retention not measured
  Window 10     : about 21.4 MiB not freed of about 21.7 MiB allocated,
                  estimated from 16 samples; retention not measured
  Native stack  : libcuda.so.595.99.02+0x29957f <- libcuda.so.595.99.02+0x260fb5
                  <- libcuda.so.595.99.02+0x2bfe8b <-
                  libcuda.so.595.99.02+0x2c0c76 (15 of 18 unwound samples)
  Native stack  : libcuda.so.595.99.02+0x4d0326 <- libcuda.so.595.99.02+0x4b2419
                  <- libcuda.so.595.99.02+0x4c30ec <-
                  libcuda.so.595.99.02+0x2991d6 (1 of 18 unwound samples)
  Native stack  : libcuda.so.595.99.02+0x25e202 <- libcuda.so.595.99.02+0x2bfdec
                  <- libcuda.so.595.99.02+0x2c0c76 <-
                  libcuda.so.595.99.02+0x3244e2 (1 of 18 unwound samples)
  Native stack  : libcuda.so.595.99.02+0x3b6151 <- libcuda.so.595.99.02+0x3b7687
                  <- libcuda.so.595.99.02+0x3d8c69 <-
                  libcuda.so.595.99.02+0x3da384 (1 of 18 unwound samples)
Status: POTENTIAL MEMORY LEAK DETECTED (2 suspects)
```

Key lines:

- `Suspect #1 [GROWING SITE] all_reduce (torch/distributed/distributed_c10d.py:3068) (allocated
  without the GIL, sampled)`, `in 5 growth windows`, 3.5% to 3.7% of what these callers allocate kept
  at every age in the four long windows.
- `Native stack : c10d::ProcessGroupNCCL::WorkNCCL::WorkNCCL ... <- c10d::ProcessGroupNCCL::initWork
  ... <- c10d::ProcessGroupNCCL::allreduce_impl ... in libtorch_cuda.so (2 of 2 unwound samples)`:
  this run's native stack stops in PyTorch's NCCL process group; it does not show the NCCL frames
  (`ncclGroupEndInternal`, `group.cc:730`) that allocate the leaked job.
- `Suspect #2 [GROWING SITE] main (scenario.py:161)`, `in 1 growth window`, `retention not measured`:
  line 161 is the one-time `(t == 1).all().item()` check after the last call, allocated in the CUDA
  driver in the last window only; it is not the per-call leak. The fixed control of the same day
  (NCCL 2.29.7) reports `NO LEAK DETECTED (host memory)`, but it opened only one growth window, so it
  does not show this line either way.

### memsage preflight report

`memsage preflight`, 2026-11-25, rendered afterwards with `memsage report`.

```text
preflight: POTENTIAL LEAK
  Potential leak at stable/src/group.cc:730 (ncclGroupEndInternal(ncclSimInfo_v22200*)): grew 327.3 MiB over 135.476 s (pid 1010164)

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
   1010164  1010156 root      1.0 GiB    1.0 GiB  complete  <case>/nccl-world1-al...

analyses of pid 1010164 (root):

=== MemSage delayed-free report ===
delayed-free conclusions unavailable(not_managed): big blocks are recorded where the allocator put them, so their accesses are not probed

=== MemSage allocator-region triage (glibc arenas) ===
persistent waste peaked at 819 MiB (RSS far above live bytes, sustained)
15 arenas; 1 carry 95% of live bytes
lazy (returned by one malloc_trim, no restart needed): 3 MiB
pinned (survives trim - holes under live blocks): 816 MiB
levers, in order of cost:
  1. call malloc_trim() periodically, or lower MALLOC_TRIM_THRESHOLD - recovers the lazy 3 MiB, effective now
  2. MALLOC_ARENA_MAX=2 on next start (95% of live bytes fit in 1 arenas; capping there trades little contention)

=== MemSage peak-memory contributors ===
(who was present at the highest RSS observed - co-residency,
 not confirmed waste; see each entry's note for what, if
 anything, was actually observed about its access)
peak RSS observed: 1877 MiB
every entry: access coverage incomplete: big blocks are not managed, so their accesses are not probed
#1 allocated at distributed_c10d.py:3068 in all_reduce <- c10d_logger.py:83 in wrapper <- scenario.py:142 in main  (native buffer, 113.4 MiB, still allocated at report time)
#2 allocated at distributed_c10d.py:3068 in all_reduce <- c10d_logger.py:83 in wrapper <- scenario.py:142 in main  (native buffer, 112.8 MiB, still allocated at report time)
#3 allocated at distributed_c10d.py:3068 in all_reduce <- c10d_logger.py:83 in wrapper <- scenario.py:142 in main  (native buffer, 31.1 MiB, still allocated at report time)
[memsage] delayed-free details written to <output>/allocations.bin.delayed_free.json
P13 metadata tax: what instances cost before they carry anything
  per-instance costs measured on this interpreter (2000 instances per shape, spread 1.8%), not modelled:
  sys.getsizeof cannot see the inline attribute values on 3.11+, so it is reported
  as the object column and is a floor, never the cost.
  covered heap: 28.5 MiB over 203,768 GC-tracked objects, 2% of RSS.
  Untracked builtins (int, str, bytes, untracked tuples and dicts) and non-GC native
  objects are outside that, and are not estimated: there is no sample of them to extrapolate.
  4,860 instances belong to types wider than the interpreter's own layout
  explains, so C code laid them out: no cost figure here, and __slots__ is not available to them.
Retention screening: 0 site(s) with an unexplained residual, 0 clean, 194 sample(s), 0 candidate death(s)
  precision: REDUCED_PRECISION (polling_only)
  note: screened population: big-object registry owners only (allocations at or above the big-object threshold, default 16 MiB)
  limit: polling evidence only: a residual proves the holder is not traversable, never that it is native

=== MemSage holders ===
Coverage: partial
No block born since the growth window's baseline is still live.

=== MemSage native memory growth (pid 1010164) ===
(code locations whose live bytes rose steadily from one third of the
 capture to their highest point; the memory may still be in use)
Potential leak at stable/src/group.cc:730 (ncclGroupEndInternal(ncclSimInfo_v22200*))
  grew 327.3 MiB over 135.476 s; 546.5 MiB live in 3,581,684 allocations at its highest point
  Python caller: torch/distributed/distributed_c10d.py:3068 (all_reduce)
  called from: stable/src/enqueue.cc:3014 (ncclEnqueueCheck(ncclInfo*)) < stable/src/collectives.cc:120 (ncclAllReduce)
  called from: stable/src/init.cc:2307 (ncclCommInitRankConfig)
```

Key lines:

- `Potential leak at stable/src/group.cc:730 (ncclGroupEndInternal(ncclSimInfo_v22200*)): grew
  327.3 MiB over 135.476 s`, `546.5 MiB live in 3,581,684 allocations at its highest point`: one
  small allocation per call that is never freed.
- `Python caller: torch/distributed/distributed_c10d.py:3068 (all_reduce)` and `called from:
  stable/src/enqueue.cc:3014 (ncclEnqueueCheck(ncclInfo*)) < stable/src/collectives.cc:120
  (ncclAllReduce)`: the path from the PyTorch call into NCCL.

### How MemSage points to the problem

The reports show host memory growing for as long as the program calls `all_reduce`. The `preflight`
report's native stack leads from the PyTorch call into NCCL, to `ncclGroupEndInternal` in `group.cc`;
the `run` report's stack for the same site stops in PyTorch's `ProcessGroupNCCL`. A user sees that
the growth is in NCCL, not in Python or PyTorch, and which NCCL function allocates it. Reading
`ncclGroupEndInternal` shows the group job freed only on the multi-rank path, which is the bug that
NCCL 2.29.7 fixes; upgrading NCCL, or avoiding a one-rank NCCL communicator, removes it.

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
`memsage run` reported `POTENTIAL MEMORY LEAK DETECTED (2 suspects)`, one of them the growing site
`all_reduce`, allocated without the GIL, with the native stack `ncclGroupEndInternal` (`group.cc:730`)
<- `ncclAllReduce`.

### How it was run

One run of the bug arm (NCCL 2.29.3) per mode, 2026-11-25. Plain (host-memory) modes.

| | `run` | `preflight` |
|---|---|---|
| MemSage build | `d4180002` | `d4180002` |
| Python | CPython 3.12 (patch version not recorded) | same |
| PyTorch | 2.11.0+cu130 | same |
| Libraries | NCCL 2.29.3, loaded in place of torch's own | same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

### What MemSage reported on the bug

- `preflight`: `POTENTIAL LEAK` at `group.cc:730` (`ncclGroupEndInternal`), 327.3 MiB over 135 s.
- `run`: `POTENTIAL MEMORY LEAK DETECTED (2 suspects)`, one the growing site `all_reduce`
  (`distributed_c10d.py:3068`, allocated without the GIL), native stack `ncclGroupEndInternal`
  (`group.cc:730`) <- `ncclAllReduce`.

### How MemSage points to the problem

The report shows host memory growing for as long as the program calls `all_reduce`, and its native
stack leads from the PyTorch call into NCCL, to `ncclGroupEndInternal` in `group.cc`. A user sees that
the growth is in NCCL, not in Python or PyTorch, and which NCCL function allocates it. Reading
`ncclGroupEndInternal` shows the group job freed only on the multi-rank path, which is the bug that
NCCL 2.29.7 fixes; upgrading NCCL, or avoiding a one-rank NCCL communicator, removes it.

### Control

Not run on `d4180002`. On 2026-11-22, with an earlier MemSage build (`59541256`), the NCCL 2.29.7
control was `LEAK CHECK INCONCLUSIVE` (no growing site in 2 growth windows), not a clean
`NO LEAK DETECTED`. That build also did not report the bug: it showed the bug arm's growth only as
allocations with no Python frame (235.1 MiB live in one window), with no native stack and no leak
verdict.

### What the report does and does not say

- It names the allocating NCCL function and line, and the PyTorch call that reaches it.
- It does not say that the job is freed only for multi-rank communicators, or that one rank is the
  condition.
- The control has no clean result on a current build.

### Verification record

| Date | Build | Run | Outcome |
|---|---|---|---|
| 2026-11-22 | none | 3 arms x 3 launches, 1M calls | 9/9 as expected |
| 2026-11-22 | `59541256` | `run`, bug x1, fix x1 | bug `LEAK CHECK INCONCLUSIVE`, NCCL not named; fix `LEAK CHECK INCONCLUSIVE` |
| 2026-11-25 | `d4180002` | `run`, bug x1 | `POTENTIAL MEMORY LEAK DETECTED (2 suspects)`, native stack to `ncclGroupEndInternal` |
| 2026-11-25 | `d4180002` | `preflight`, bug x1 | `POTENTIAL LEAK` at `group.cc:730`, 327.3 MiB over 135 s |

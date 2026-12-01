# NCCL: a one-rank communicator allocates the 512 MiB NET shared proxy pool

[← nccl-gpu-memory](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | NCCL GPU memory |
| Application | NCCL 2.28.9 (torch 2.11.0+cu130's own nvidia-nccl-cu13 wheel, the issue's pair); fix pair built from NCCL `dev` at `13fec257` and `75cf8f6f` |
| Upstream report | [NVIDIA/nccl#2363](https://github.com/NVIDIA/nccl/issues/2363), open; fixed on `dev` by [`75cf8f6f`](https://github.com/NVIDIA/nccl/commit/75cf8f6f1988fb872a96aab103c5602855754c86) (2026-10-13), in no release as of v2.32.6-1 |
| Fix / control | NCCL at `75cf8f6f`, "init: make single-rank communicators cheap to create"; its parent `13fec257` is a second bug arm one commit away |
| MemSage status | Reported |

### Summary

A one-rank NCCL communicator cannot talk to any other rank, yet NCCL 2.28.9 sets it up like any other:
64 channels and, on the eager-connect path, the NET proxy's shared pool of
64 channels x 16 steps x 512 KiB = 512 MiB of GPU memory. A `dist.new_group([rank])` group is
initialized at its first collective, so the allocation happens in the middle of a running job; in the
issue it crashed a serving process with `Failed to CUDA calloc 536870912 bytes`. With
`NCCL_CUMEM_ENABLE=0`, memory outside PyTorch's allocator at the first collective is 666.0 MiB on 2.28.9
and 770.0 MiB at the fix's parent, against 258.0 MiB with the fix.

### Root cause

In NCCL 2.28.9, communicator setup sends `ncclProxyMsgSharedInit` to the local NET proxy unconditionally
on the eager-connect path. That reaches `sharedNetBuffersInit()` in `src/transport/net.cc`, which does
`ncclCudaCalloc(&state->cudaBuff, nChannels * NCCL_SHARED_STEPS * p2pChunkSize)`. Ring and tree setup
already skip `nRanks == 1`; this path does not. The eager path applies with `NCCL_RUNTIME_CONNECT=0`, or
with `NCCL_CUMEM_ENABLE=0` and wherever cuMem is unsupported. The fix clamps `nChannels` to 1 for
`nRanks == 1` and skips the NET proxy connect, `SharedInit` and the topology XML exchange.

### Reproduction

- The issue's reproducer at world size 1 inside a small training loop: `init_process_group("nccl")`,
  `groups = [dist.new_group([r]) for r in range(world_size)]`, an fp32 `Linear(4096, 4096)` trained with
  SGD for 8 steps with `dist.all_reduce(grad, group=groups[rank])` each step.
- Arms: `bug` (2.28.9 wheel), `parent` (`13fec257`, 2.32.4a5) and `fixed` (`75cf8f6f`); each library is
  identified at run time by the file it is loaded from.
- Settings: `NCCL_CUMEM_ENABLE=0` (primary; the eager path with the issue's allocation) and NCCL's
  defaults.
- Deviations: one GPU and one rank instead of 8 ranks on 8x B300; the eager path is forced with
  `NCCL_CUMEM_ENABLE=0`.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.11.0+cu130, CPython 3.12.7.

### Measured impact

Measured without MemSage, at the first collective on the one-rank group; 3 repeats per arm and setting,
identical bytes. "External" is the process's GPU memory (NVML) minus PyTorch's reserved bytes.

| | Bug (2.28.9) | Parent (`13fec257`) | Fixed (`75cf8f6f`) |
|---|---|---|---|
| `NCCL_CUMEM_ENABLE=0`: external | 666.0 MiB | 770.0 MiB | 258.0 MiB |
| `NCCL_CUMEM_ENABLE=0`: NCCL's `net.cc` allocation | 536,870,912 B (`net.cc:656`) | 536,870,912 B (`net.cc:694`, `sharedNetBuffersInit`) | none |
| `NCCL_CUMEM_ENABLE=0`: collective channels | 64 | 64 | 1 |
| Defaults: external | 542.0 MiB | 646.0 MiB | 268.0 MiB |
| PyTorch reserved / allocated change | 0 / 0 | 0 / 0 | 0 / 0 |

The fix commit alone removes exactly 512.0 MiB with `NCCL_CUMEM_ENABLE=0` (the pool) and 378.0 MiB with
defaults (63 channels' cost). About 258-268 MiB remain in every arm; they are not in NCCL's allocation
log and are not part of the bug. The issue's failure (`Failed to CUDA calloc 536870912 bytes` with
400 MiB free) was observed during triage, not in a recorded run.

### Limitations

- One GPU and one rank; the eager path is forced with `NCCL_CUMEM_ENABLE=0`. With defaults the pool is
  not allocated on this host, only the channel cost.
- `bug` is 2.28.9, while `parent` and `fixed` are 2.32.4a5 builds; only that pair is a one-commit
  comparison.
- The remaining ~258 MiB per process is not explained.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` warns that one NCCL communicator with one rank holds
512.1 MiB of device memory ("one rank has no peer, so its transport buffers are never used"), names
where NCCL allocated 512.0 MiB of it (`sharedNetBuffersInit`, `transport/net.cc:656`) and names the
fix. On the fixed NCCL it reports no finding and 0.0 MiB of NCCL memory. `memsage run --torch` gave no
verdict on this memory: "outside-allocator memory not judged (too few points)".

### How it was run

With `NCCL_CUMEM_ENABLE=0`. The bug's `preflight` result is one launch on 2026-11-22; the control's
`preflight` and both arms' `run` are 3 launches each on an earlier build the same day, at which the bug
arm gave the same warning (3/3).

| | |
|---|---|
| MemSage build | 1.0.0 development builds: `5efbc4f3` (bug `preflight`); `d87fda2e` (control `preflight`, `run`, and the earlier bug `preflight`) |
| Python | CPython 3.12.7 |
| PyTorch | 2.11.0+cu130 |
| NCCL | 2.28.9 (bug); control `75cf8f6f` |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### What MemSage reported on the bug

The report's headline and its "GPU memory outside the PyTorch allocator" check, as recorded (other
checks left out):

```text
preflight: WARN
  [warn] GPU memory outside the PyTorch allocator
      rank 0: 1 NCCL communicator with one rank holds 512.1 MiB of device memory on cuda:0, as of step 5: one rank has no peer, so its transport buffers are never used.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 512.1 MiB (1 communicator in the registry; survival judged), PyTorch other 0.0 MiB, libcublas.so.13 16.3 MiB.
      Where it was allocated:
        NCCL 512.0 MiB in 1 allocation at sharedNetBuffersInit (transport/net.cc:656) <- proxySharedInit (transport/net.cc:706) <- proxyProgressAsync (proxy.cc:1496)
        NCCL 0.1 MiB in 194 more allocations elsewhere (see --json)
        libcublas.so.13 16.0 MiB in 2 allocations at libcublas.so.13+0x5b45ee <- libcublas.so.13+0x585c43 <- libcublas.so.13+0x5c38d3
        libcublas.so.13 0.3 MiB in 4 more allocations elsewhere (see --json)
      Checked over 5 steps (1.3 s).
      -> Use an NCCL release with NVIDIA/nccl 75cf8f6f (one-rank communicators made cheap), or avoid NCCL for one-rank groups: skip their collectives, or create them with backend='gloo'. With NCCL_CUMEM_ENABLE=0 (or wherever cuMem is unavailable) NCCL also allocates its 512 MiB NET proxy pool for them.
```

In the JSON, the NCCL charge is 536,935,268 B (the 512 MiB pool plus 63 KiB). The site is the
issue's own line: NCCL's log gives `transport/net.cc:656` for the pool in the 2.28.9 wheel.

### How MemSage points to the problem

The warning names the owner (NCCL), the cause in plain terms (a communicator with one rank, which has
no peer), the size (512.1 MiB) and the NCCL function that allocated it, `sharedNetBuffersInit`. Its
remedy lists the fixes a user can act on: an NCCL with the upstream fix commit, skipping collectives on
one-rank groups, or creating those groups with `backend='gloo'`. None of this memory is visible to
PyTorch's allocator, whose reserved bytes do not change.

### Control

`preflight --torch` on NCCL `75cf8f6f`: no finding, NCCL 0.0 MiB, no `sharedNetBuffersInit` row
(3/3). `run --torch`: outside-allocator memory not judged (too few points), as on the bug.

### What the report does and does not say

- `preflight` warns, names the allocation site and gives the fix.
- `run` mode does not judge this memory: its growth windows need at least 30 s, longer than this job,
  and the pool is allocated once.
- With an earlier build (before the one-rank rule), `preflight` charged the same 512.1 MiB to NCCL
  without a warning; before MemSage tracked memory outside the allocator, the only sign in `run` was an
  unattributed NVML estimate.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-20 | none | 3 per arm and setting without MemSage | reproduced, identical bytes |
| 2026-11-22 | `d87fda2e` | `preflight --torch`, 3 per arm | bug: warns 3/3 with the `net.cc:656` site; control: no finding 3/3 |
| 2026-11-22 | `d87fda2e` | `run --torch`, 3 per arm | no verdict on this memory (too few points), both arms |
| 2026-11-22 | `5efbc4f3` | `preflight --torch`, bug x1 | warns, as quoted above |

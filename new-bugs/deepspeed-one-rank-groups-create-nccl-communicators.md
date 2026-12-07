# DeepSpeed: single-GPU ZeRO creates NCCL communicators for one-rank groups

[← new-bugs](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | New bug found by MemSage (GPU memory outside the PyTorch allocator) |
| Application | DeepSpeed master `a6f3beb1` (0.20.3), ZeRO-2 and ZeRO-3, PyTorch 2.14.1+cu130 (NCCL 2.30.7); also seen in DeepSpeed 0.19.7 |
| Upstream report | [deepspeedai/DeepSpeed#9240](https://github.com/deepspeedai/DeepSpeed/issues/9240), open, filed by us after MemSage found it. The NCCL side is [NVIDIA/nccl#2363](https://github.com/NVIDIA/nccl/issues/2363), open |
| Fix / control | [PR #9241](https://github.com/deepspeedai/DeepSpeed/pull/9241), open: run broadcast, barrier, all-reduce, all-gather and reduce-scatter locally on a one-rank group. The control is DeepSpeed `a6f3beb1` with that PR's change applied |
| MemSage status | Attributed |

### Summary

With one process on one GPU (world size 1), DeepSpeed ZeRO still passes every collective to NCCL, on
groups whose only member is this rank. The first collective on such a group makes NCCL create a
communicator for it, and NCCL gives a one-rank communicator its full set of channels and buffers,
although nothing is ever exchanged with another rank. ZeRO-1/2 create one such communicator and
ZeRO-3 two. In the reproduction the process holds 566 MiB of device memory outside PyTorch's
allocator at ZeRO-2 and 952 MiB at ZeRO-3, against 84 MiB at both stages with the fix: 482 MiB and
868 MiB for communicators that never communicate, with identical losses. Single-GPU ZeRO, for
example with CPU offload to fit a model on one card, pays this on every run.

### How MemSage found it

`memsage preflight --torch` on a configuration case,
[axolotl-lora-ignores-load-in-4bit](../configuration/axolotl-lora-ignores-load-in-4bit.md), a
single-GPU Axolotl ZeRO-2 run on DeepSpeed 0.19.7, warned through its external-buffer check (B15)
that 2 NCCL communicators, each with one rank, created for DeepSpeed's process groups, held 776.0 MiB
on the GPU, 768 MiB of it at NCCL's `initChannel`. That was not that case's bug. Following it to
DeepSpeed's communication layer gave this bug. No earlier DeepSpeed report existed, so we reported
it upstream and proposed the fix.

### Root cause

In `deepspeed/comm/comm.py` every collective goes straight to the backend, whatever the size of the
group:

```python
def all_reduce(tensor, op=ReduceOp.SUM, group=None, async_op=False, ...):
    global cdb
    return cdb.all_reduce(tensor, op, group, async_op)
```

At ZeRO-1/2, `_get_data_parallel_group` clones the world group (`_clone_world_group`,
`new_group(ranks=[0])`), `_broadcast_model` broadcasts every parameter to it, and each step
all-reduces on it: one communicator. At ZeRO-3 `Init`'s parameter broadcast, the parameter
all-gathers, the gradient reduce-scatters and the optimizer's barriers create two. NCCL builds each
one-rank communicator with 64 collective, 64 CollNet and 64 p2p channels and their buffers. A
collective on a one-rank group needs no communication: broadcast, barrier and the reductions leave the
data as it is, and all-gather and reduce-scatter copy the input to the output. PR #9241 does that in
`deepspeed.comm` when the group has one rank, so no communicator is created:

```python
    if _is_single_rank(group) and src == cdb.get_rank():
        return _local_result(async_op)
    return cdb.broadcast(tensor=tensor, src=src, group=group, async_op=async_op)
```

### Reproduction

- Workload: the issue's script. Four `Linear(1024, 1024)` layers, AdamW, bf16, micro-batch 8, three
  steps of `deepspeed.initialize` / `engine.backward` / `engine.step`, in one plain `python` process
  with `RANK=0`, `LOCAL_RANK=0`, `WORLD_SIZE=1`.
- The measure is the process's device memory outside PyTorch's allocator after the three steps: the
  driver's per-process figure (`nvidia-smi --query-compute-apps`) minus
  `torch.cuda.memory_reserved()`, against the same figure after the first CUDA allocation. With
  `NCCL_DEBUG=INFO`, each `Init COMPLETE` line is one communicator NCCL created.
- Bug: DeepSpeed master `a6f3beb1` (0.20.3) as is. Control: the same with PR #9241's change. Each at
  ZeRO-2 and ZeRO-3.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.112.07, DeepSpeed from
  source, torch 2.14.1+cu130 (NCCL 2.30.7), CPython 3.12.8.

### Measured impact

Measured without MemSage, one launch per variant and stage:

| ZeRO stage | | NCCL communicators | Outside PyTorch's allocator | Losses (3 steps) |
|---|---|---|---|---|
| 2 | Bug | 1 (`nranks 1`) | 593,494,016 B (566 MiB) | 0.012297, 0.012331, 0.012835 |
| 2 | Control (PR #9241) | 0 | 88,080,384 B (84 MiB) | the same |
| 3 | Bug | 2 (`nranks 1` each) | 998,244,352 B (952 MiB) | the same |
| 3 | Control (PR #9241) | 0 | 88,080,384 B (84 MiB) | the same |

The communicators cost 482 MiB at ZeRO-2 and 868 MiB at ZeRO-3, the issue's figures. Each NCCL init
logs `64 coll channels, 64 collnet channels, 0 nvls channels, 64 p2p channels`. The remaining 84 MiB
is the same with and without the fix and is not NCCL's. The issue also measured ZeRO-1, the same as
ZeRO-2 (1 communicator, 566 MiB).

### Limitations

- One model, one GPU, one NCCL version, one launch per variant and stage.
- The control is an unmerged fix applied to `a6f3beb1`, not a released DeepSpeed.
- `preflight` was run at ZeRO-2 only, with the engine bound by hand (below); without that binding
  MemSage checks nothing about this memory on DeepSpeed 0.20.

## Part 2: MemSage report

### Verdict

**Attributed.** DeepSpeed 0.20.3 is a version MemSage's automatic ZeRO-1/2 binding does not
support, and without a bound model `preflight` does not run the outside-allocator check; its report
says so and gives the two calls to add. With the engine bound that way (`session.bind` after
`deepspeed.initialize`, `session.update_completed()` after each applied `engine.step()`),
`memsage preflight --torch` shows the bug's memory and its owner: NCCL holds 388.0 MiB outside the
PyTorch allocator, 384.0 MiB of it in 192 allocations at `initChannel` under `setupChannel` and
`initTransportsRank`, and 4.0 MiB at `devCommSetup`, from a communicator's init. On the control, run
the same way on the same build, NCCL has no memory. But neither report warns: on both the check is
information only, and both say "no findings".

Why there was no warning: the rule that warned on the Axolotl run, that a communicator with one rank
holds device memory, judges the communicators in MemSage's ledger, and in both launches the ledger
refused NCCL's lifecycle hooks (`family_refused:nccl`, refused at `prepare@capacity`). Its
communicator table stayed empty (`live 0`, `terminated 0`), so the rule found no live one-rank
communicator (`single_rank_live 0`), although it recorded `world_size 1` and one one-rank group.
It still reports itself as judged; only its companion rule, about communicators accumulating, is
marked not judged for the refusal. The ledger still recorded the allocations themselves, which is
why it is attributed to NCCL. Why the hooks were refused on this build was not investigated.

The 388.0 MiB is the ledger's attributed figure. The driver's per-process difference between bug and
control in the baseline is 482 MiB; MemSage's attribution accounts for 388.0 MiB of it, and the
other 94 MiB is not attributed.

### How it was run

`memsage preflight --torch -o CAPTURE workload.py --variant {bug,release} --stage 2 --pace 1 --bind
--output X.json`, one launch per arm, each from its DeepSpeed checkout, 2026-12-07, with MemSage
built from memsage-core main `205f66e37` (1.0.0); then `memsage report` on each capture. `--bind`
makes the workload bind the engine to MemSage's session as the report advises. The control's launch
used the same build, environment and arguments. Each arm was also launched once without `--bind`.

| | |
|---|---|
| Python | CPython 3.12.8 |
| PyTorch | 2.14.1+cu130 |
| Libraries | DeepSpeed master `a6f3beb1` (0.20.3) from source, NCCL 2.30.7 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.112.07 |

### memsage preflight report

Bug, unbound (no `--bind`), `memsage report <capture>`, its preflight section:

```text
preflight: no findings, but the model checks did not run
  Not checked: the model checks (LoRA setup, optimizer membership, update eligibility, phase memory, sharding, GPU sharing, requested optimizations, dead references, storage lifetimes, generation engine sleep, GPU memory outside the PyTorch allocator, learning signal) — the loop runs DeepSpeed ZeRO stage 1 or 2 in a configuration automatic binding does not support (deepspeed_version:0.20.3); after deepspeed.initialize, call session.bind(model=engine.module, optimizers=[engine.optimizer.optimizer]), and right after each engine.step() (each engine.train_batch() for a pipeline engine), call session.update_completed() if engine.was_step_applied() is true (a micro-batch before the accumulation boundary, or a step skipped on overflow, is not an update).
  [skip] GPU memory outside the PyTorch allocator
      GPU memory outside the PyTorch allocator could not be judged.
      Checked over 0 steps, to process exit.
      Not checked: GPU memory outside the PyTorch allocator — no model or optimizer was bound, so no step was observed.
      note: Each rank's evidence is in --json.
  [skip] 1 check not decided (why: --json): Losses, gradients and parameter updates with no learning signal
```

The control's unbound report was the same.

Bug, bound (`--bind`), `memsage report <capture>`, its preflight section (the summary and
per-process sections that follow are cut):

```text
preflight: no findings
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 3 (rank 0): NCCL 388.0 MiB, libcublas.so.13 16.3 MiB.
      Where it was allocated:
        NCCL 384.0 MiB in 192 allocations at initChannel (channel.cc:44, 48, 60) <- setupChannel (init.cc:793) <- initTransportsRank (init.cc:1555)
        NCCL 4.0 MiB in 2 allocations at devCommSetup (init.cc:587, 589) <- initTransportsRank (init.cc:1690) <- ncclCommInitRankFunc (init.cc:1921)
        libcublas.so.13 8.1 MiB in 3 allocations (no symbols) [from runtime/engine.py:3197 in DeepSpeedEngine.forward]
        libcublas.so.13 8.1 MiB in 3 allocations (no symbols)
      Checked over 3 steps, to process exit (5.1 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 3 steps, to process exit (5.1 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (3 in all, 0.39 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Losses, gradients and parameter updates with no learning signal
```

Control, the same command with `--variant release`:

```text
preflight: no findings
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 3 (rank 0): libcublas.so.13 16.3 MiB.
      Where it was allocated:
        libcublas.so.13 8.1 MiB in 3 allocations (no symbols) [from runtime/engine.py:3197 in DeepSpeedEngine.forward]
        libcublas.so.13 8.1 MiB in 3 allocations (no symbols)
      Checked over 3 steps, to process exit (5.2 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 3 steps, to process exit (5.2 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (3 in all, 0.37 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Losses, gradients and parameter updates with no learning signal
```

In `memsage report --json`, the external-buffer check's rank-0 rules on the bug:

```text
communicators_accumulate:        judged false, reasons family_refused:nccl, too_few_boundaries; registry live 0, terminated 0
single_rank_communicator_memory: judged true, world_size 1, one_rank_groups 1, single_rank_live 0, threshold 16 MiB
external bytes at step 3:        nccl 406,847,488 B (388.0 MiB), libcublas.so.13 17,041,408 B
ledger family nccl:              registered false, observed false, refused at prepare@capacity
```

The control's are the same, without the `nccl` bytes. Both arms trained the baseline's losses and
held the same bytes outside the allocator as in the baseline (593,494,016 B and 88,080,384 B).

Key lines:

- `the loop runs DeepSpeed ZeRO stage 1 or 2 in a configuration automatic binding does not support
  (deepspeed_version:0.20.3); after deepspeed.initialize, call session.bind(...)`: unbound, nothing
  about this memory is checked, and the report says how to bind.
- `NCCL 388.0 MiB`: bound, the bug's memory outside the allocator, with its owner. The control's
  line has only `libcublas.so.13 16.3 MiB`.
- `NCCL 384.0 MiB in 192 allocations at initChannel ... <- setupChannel ... <- initTransportsRank`:
  the memory is NCCL's per-channel setup during a communicator's init, not anything a collective
  allocates.
- `[info]` and `preflight: no findings`: information only, on both arms. `single_rank_live 0` with
  `family_refused:nccl` is why the one-rank rule did not fire.

### How MemSage points to the problem

The bound report says that NCCL holds 388.0 MiB on a single-GPU, world-size-1 run, nearly all of it
allocated by `initChannel` while a communicator was initialized. A process with no peer has nothing
to exchange, so any NCCL communicator it creates can only be for a group of itself, and its channel
buffers are never used. That leads to the groups DeepSpeed creates at world size 1 and to
`deepspeed.comm`, which hands their collectives to NCCL; the control, with PR #9241's local path,
has no NCCL memory at all. On the Axolotl run, where MemSage saw the communicators, it said this
directly: a warning that one-rank communicators held the memory. Here, with NCCL's hooks refused, it
shows the memory and its owner but leaves that inference to the reader.

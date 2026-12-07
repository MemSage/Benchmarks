# PyTorch FSDP2 / DTensor: fused AdamW leaks one `DTensorSpec` reference per parameter per step

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | PyTorch 2.11.0+cu130 (FSDP2 `fully_shard`, DTensor, `AdamW(fused=True)`); the bug is in 2.10 and 2.11 |
| Upstream report | [pytorch/pytorch#181761](https://github.com/pytorch/pytorch/issues/181761) (FSDP2 training, about 80 `DTensorSpec` per step on 1 GPU), [pytorch/pytorch#188174](https://github.com/pytorch/pytorch/issues/188174) (+57.6 GB host RAM over about 102k steps in production); fixed. Introduced by [PR #161695](https://github.com/pytorch/pytorch/pull/161695) |
| Fix / control | [PR #181792](https://github.com/pytorch/pytorch/pull/181792), first released in 2.13.0. The control is torch 2.13.0+cu130 (not a single-commit pair) |
| MemSage status | Reported |

### Summary

On torch 2.10 and 2.11, every fused AdamW step on DTensor parameters leaks one native reference to a
`DTensorSpec` per parameter. The specs are never freed, not by `gc.collect()` and not after the model
and optimizer are deleted. In real FSDP2 training with 80 parameters, the live `DTensorSpec` count
grows by exactly 80 per step (2,006 -> 24,006 over steps 25-300) and host RSS by 52-61 kB per step;
2.13.0 stays flat. CUDA memory is flat in both: the leak is in host memory.

### Root cause

PR #161695 moved `OpSchema._recompute_comparison_key` into C++
(`torch/csrc/autograd/python_variable.cpp`). On the path without static kwargs it passes
`args_to_hash_tup.release().ptr()` to `PyTuple_Pack`. `PyTuple_Pack` takes its own references, so the
reference released from the RAII wrapper is never dropped, and every `DTensorSpec` in the schema's
`args_schema` leaks one reference.

The trigger: for each tensor argument of `aten::_fused_adamw_`, the DTensor dispatcher builds a new
`OpSchema` with a new `DTensorSpec` in `OpDispatcher._try_replicate_spec_for_scalar_tensor` (the step
count scalar), once per parameter per step. PR #181792 changes `release().ptr()` to `.ptr()`. 2.12.0
and later also avoid the trigger for these ops (PRs #174879 and #178301), so 2.13.0 calls
`_try_replicate_spec_for_scalar_tensor` 0 times.

### Reproduction

- `torchrun --standalone --nproc_per_node=1`, NCCL, world size 1. `nn.Sequential(40 x
  nn.Linear(256, 256))`, fp32, `fully_shard` per layer and on the root: 80 Shard(0) DTensor
  parameters. Real forward (`model(randn(4, 256)).sum()`), backward, `AdamW(lr=1e-4, fused=True)`,
  `zero_grad()`; 300 steps, counting live `DTensorSpec` objects every 25 steps after `gc.collect()`.
- Also: a minimal optimizer reproducer (8 DTensor parameters, assigned gradients, fused vs foreach
  AdamW) and the upstream regression test.
- For MemSage, the training loop was run for 6,000 steps (the 300-step run ends before a growth
  window can open).
- Deviations: one rank, no collectives; 300 steps instead of 100. The upstream loss is unbounded and
  becomes NaN at step 101 on both versions; the leak rate is the same before and after.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), CPython 3.12.15, torch 2.11.0+cu130
  (NCCL 2.28.9) and 2.13.0+cu130.

### Measured impact

Without MemSage (2026-10-24), 21-run matrix, all valid, identical across 3 repetitions:

| Arm | 2.11.0 (bug) | 2.13.0 (fixed) |
|---|---|---|
| FSDP2 training, live `DTensorSpec` (steps 25 / 50 / 300) | 2,006 / 4,006 / 24,006, +80.00 per step | 86, flat |
| FSDP2 training, left after teardown | 24,086 | 86 |
| FSDP2 training, host RSS slope (recorded) | +52 to 61 kB/step | +0.02 to 0.03 kB/step |
| Minimal reproducer, fused AdamW | 204 / 404 / 2,004 (steps 25 / 50 / 250), +8.00 per step | 12, flat |
| Minimal reproducer, foreach AdamW (2.11.0) | 12, flat | not run |
| Upstream regression test | fails: spec alive after `del`, refcount 2 | passes |

CUDA allocated memory is flat in every run.

### Limitations

- 2.11.0 against 2.13.0 measures the root fix and the trigger fixes together; the upstream test is
  the arm that isolates the root defect.
- One rank on one GPU; no multi-rank FSDP2.

## Part 2: MemSage report

### Verdict

**Reported.** Plain `memsage preflight` reported a `POTENTIAL LEAK` at
`distributed/tensor/_dispatch.py:694`, in `_try_replicate_spec_for_scalar_tensor`: 121.4 MiB in
2.04 M allocations, called from the training step. That is the upstream trigger site. `memsage run`
reported `POTENTIAL MEMORY LEAK DETECTED (3 suspects)`, two of them the growing site
`OpDispatcher._try_replicate_spec_for_scalar_tensor`. Neither names the holder, a leaked C++
reference.

With a 2026-12-04 build that analyses FSDP2 ranks under `--torch`, `memsage preflight --torch` in its
default 10-step form also reported the leak at `_dispatch.py:694`, and `memsage run --torch` named it
as its first suspect. `preflight --torch --seconds 600` did not judge it (below).

### How it was run

One run of the bug per mode, on the 6,000-step FSDP2 training loop (`diagnosis_w1.py`), launched as
a single rank (`RANK=0`, `WORLD_SIZE=1`): `run` on 2026-11-30 (all 6,000 steps, exit status 0),
`preflight` on 2026-11-27.

| | `run --no-live` | `preflight` (plain) |
|---|---|---|
| MemSage build | captured with a development build of 2026-11-29; the report was rendered on 2026-12-04 with a development build of that day | 2026-11-27 |
| Python | CPython 3.12.15 | CPython 3.12.15 |
| PyTorch | 2.11.0+cu130 (NCCL 2.28.9) | 2.11.0+cu130 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

Before 2026-12-04, `preflight --torch` could not analyse this FSDP2 rank and gave only an unrelated
warning (fused AdamW ran foreach). The `--torch` runs below used a build of 2026-12-04 that reads
FSDP2's DTensor parameters, gradients and optimizer state through each rank's local shard.

### memsage run report

`memsage run --no-live`, 2026-11-30, rendered on 2026-12-04 with `memsage report`.

```text
memsage · torch · rank 0 · <host> · overhead not measured   collector 32.2 ms CPU/s, peak RSS 81.1 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (no target process sample)
No sustained CUDA growth over steps 3-6,001

CPU MEMORY
  host peak       1,523.7 MiB       highest resident memory of the training process
  host forecast   203.8 MiB/s       cgroup
                                    /user.slice/user-1001.slice/user@1001.service/app.slice/
                                    run-r2dd50c27836d44dc8107f152c63e73d4.scope rising toward its 40,960.0 MiB limit;
                                    about 197 s left when warned; a forecast, not an OOM
  process peak    1,523.6 MiB       pid 122467's own highest resident memory (the kernel's high-water mark, VmHWM); it
                                    ended without its last result (killed, or its connection lost); read from the record
                                    it left; 20.0 MiB in big blocks were live when it stopped
  peak sampled    1,523.6 MiB       highest RSS sampled at an allocation or a big block's free, 0 MiB below the
                                    high-water mark; running then: _group_tensors_by_device_and_dtype
                                    (torch/utils/_foreach_utils.py:47) ← step (workloads/w1_train.py:56) ← …
  big at peak     20.0 MiB          blocks of 16.0 MiB or more live at the sampled peak: 20.0 MiB at
                                    LiveFacts.attach_cuda (bridge/live_facts.py:2305) ← …
  big allocations 1,326.0 MiB       61 blocks of 16.0 MiB or more, by Python stack: 846.4 MiB in 47 at sample
                                    (workloads/common.py:32) ← …; 260.0 MiB in 4 at LiveFacts.attach_cuda
                                    (bridge/live_facts.py:2305) ← …; 157.3 MiB in 8 at get_objects
                                    (memsage/gc_safe.py:23) ← …

GPU MEMORY
  GPU peak        58.0 MiB          highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  58.0 MiB          the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   66.0 MiB          allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  57.4 MiB          tracked requested bytes; step 1 in optimizer; steady 57.9 MiB in backward (steps
                                    2-3), -0.5 MiB; startup 57.4 MiB in optimizer; batches during step 1 unknown (no
                                    batch from a DataLoader was seen); peak moved 1 times, last optimizer -> backward at
                                    step 2
    INTERMEDIATE  20.1 MiB          35% of the peak
    ACTIVATION    18.9 MiB          33% of the peak
    AUTOGRAD      18.2 MiB          32% of the peak
    call site     10.0 MiB          FSDPParam._init_sharded_param:390 (torch) <- <module>:37 <- <module>:21; ACTIVATION;
                                    17% of the peak; from step 1's startup peak
    call site     10.0 MiB          DefaultAllocMixin.allocate:59; AUTOGRAD; 17% of the peak
    call site     10.0 MiB          Adam._init_group:178 (torch) <- step:56 <- <module>:66 <- <module>:21; INTERMEDIATE;
                                    17% of the peak
    call site     10.0 MiB          Adam._init_group:182 (torch) <- step:56 <- <module>:66 <- <module>:21; INTERMEDIATE;
                                    17% of the peak
    call site     9.1 MiB           Linear.forward:134 (torch) <- step:54 <- <module>:66 <- <module>:21; ACTIVATION; 16%
                                    of the peak
    call site     8.1 MiB           AddmmBackward0 ← Linear.forward:134 (torch) <- step:54 <- <module>:66 <-
                                    <module>:21; AUTOGRAD; 14% of the peak
  cuda:0 allocator at peak
                  64.0 MiB          reserved; read at the boundary after step 1; allocated 57.5 MiB, active 57.5 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 6.5 MiB: 6.5 MiB
                                    in split blocks, 0 MiB other; outside the allocator unavailable (no target process
                                    sample)
  cuda:0 outside the allocator
                  unavailable (no target process sample)
                                    outside the allocator: not judged (no target process sample)
  cuda:0 outside the step
                  19.6 MiB          tracked requested bytes, not in the step peaks; setup 19.6 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 57.4 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 810 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 99.7%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  ⚠  POTENTIAL MEMORY LEAK DETECTED (3 suspects)                    ║
║     Evidence: potential leak at                                    ║
║               OpDispatcher._try_replicate_spec_for_scalar_tensor   ║
║               (torch/distributed/tensor/_dispatch.py:694)          ║
╚════════════════════════════════════════════════════════════════════╝
Suspect #1  [GROWING SITE]  OpDispatcher._try_replicate_spec_for_scalar_tensor (torch/distributed/tensor/_dispatch.py:694)
  Evidence      : potential leak at
                  OpDispatcher._try_replicate_spec_for_scalar_tensor
                  (torch/distributed/tensor/_dispatch.py:694); in 3 growth
                  windows
  Window 2      : 6.4 MiB not freed of 11.1 MiB allocated; 58% of its first-half
                  bytes kept (cut: deadline)
  Window 3      : 5.6 MiB not freed of 9.6 MiB allocated; 58% of its first-half
                  bytes kept (cut: deadline)
  Window 4      : 5.2 MiB not freed of 8.9 MiB allocated; 58% of its first-half
                  bytes kept (cut: deadline)
  Native stack  : PyType_GenericAlloc in python3.12 <- pybind11_object_new in
                  libtorch_python.so <- type_call in python3.12 <-
                  pybind11_meta_call in libtorch_python.so (29 of 29 unwound
                  samples)
Suspect #2  [GROWING SITE]  OpDispatcher._try_replicate_spec_for_scalar_tensor (torch/distributed/tensor/_dispatch.py:692)
  Evidence      : potential leak at
                  OpDispatcher._try_replicate_spec_for_scalar_tensor
                  (torch/distributed/tensor/_dispatch.py:692); in 3 growth
                  windows
  Window 2      : 5.2 MiB not freed of 8.1 MiB allocated; 64% of its first-half
                  bytes kept (cut: deadline)
  Window 3      : 4.6 MiB not freed of 7.1 MiB allocated; 64% of its first-half
                  bytes kept (cut: deadline)
  Window 4      : 4.2 MiB not freed of 6.6 MiB allocated; 64% of its first-half
                  bytes kept (cut: deadline)
Suspect #3  [GROWING SITE]  <lambda> (<string>:1)
  Evidence      : potential leak at <lambda> (<string>:1); in 3 growth windows
  Window 2      : 5.2 MiB not freed of 5.2 MiB allocated; 100% of its first-half
                  bytes kept (cut: deadline)
  Window 3      : 4.6 MiB not freed of 4.6 MiB allocated; 100% of its first-half
                  bytes kept (cut: deadline)
  Window 4      : 4.2 MiB not freed of 4.2 MiB allocated; 100% of its first-half
                  bytes kept (cut: deadline)
Status: POTENTIAL MEMORY LEAK DETECTED (3 suspects)
```

Key lines:

- `Suspect #1 [GROWING SITE] OpDispatcher._try_replicate_spec_for_scalar_tensor
  (torch/distributed/tensor/_dispatch.py:694)` and `Suspect #2` at `:692`, each in 3 growth
  windows: the DTensor dispatcher keeps allocating memory it does not free.
- `Suspect #3 [GROWING SITE] <lambda> (<string>:1)`: a third growing site with no source file.
- `No sustained CUDA growth over steps 3-6,001`: the leak is not in GPU memory.

### memsage preflight report

`memsage preflight`, 2026-11-27, rendered afterwards with `memsage report`.

```text
preflight: POTENTIAL LEAK
  Potential leak at distributed/tensor/_dispatch.py:694 (_try_replicate_spec_for_scalar_tensor): grew 121.4 MiB over 626.446 s (pid 156773)
  Potential leak at <string>:1 (<lambda>): grew 28.0 MiB over 615.206 s (pid 156773)

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
    156773   156764 root    577.8 MiB  557.3 MiB  complete  <case>/pytorch-fsdp2-...
host-memory analyses of pid 156773 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention, holders; memsage report --verbose

=== MemSage native memory growth (pid 156773) ===
(code locations, native code or the Python function that allocated
 Python objects, whose live bytes rose by at least 4.0 KiB in at least half
 of the steps after step 2
 and in one of the last 2; the memory may still be in use)
Potential leak at distributed/tensor/_dispatch.py:694 (_try_replicate_spec_for_scalar_tensor)
  grew 121.4 MiB over 626.446 s; 121.4 MiB live in 2,040,803 allocations at its highest point
  Python objects allocated in this function; Python caller: pytorch-fsdp2-dtensorspec-leak/workloads/w1_train.py:56 (step)
Potential leak at <string>:1 (<lambda>)
  grew 28.0 MiB over 615.206 s; 28.0 MiB live in 408,176 allocations at its highest point
  Python objects allocated in this function; Python caller: pytorch-fsdp2-dtensorspec-leak/workloads/w1_train.py:56 (step)
```

Key lines:

- `Potential leak at distributed/tensor/_dispatch.py:694 (_try_replicate_spec_for_scalar_tensor):
  grew 121.4 MiB over 626.446 s`.
- `121.4 MiB live in 2,040,803 allocations at its highest point`: millions of small objects, about
  340 per step.
- `Python caller: pytorch-fsdp2-dtensorspec-leak/workloads/w1_train.py:56 (step)`: the optimizer step.

### memsage preflight --torch and run --torch reports

One run of the bug (PyTorch 2.11.0+cu130) per mode on 2026-12-04, and one of the control (PyTorch
2.13.0+cu130) in the two modes that report the leak, launched with torchrun as one process
(`diagnosis_w1.py --steps 6000 --every 100`); CPython 3.12.15, NVIDIA RTX PRO 4500 Blackwell, driver
595.112.07.

| Mode | Steps | Bug (2.11.0) | Control (2.13.0) |
|---|---|---|---|
| `preflight --torch` (default: 10 steps, checks over the first 5) | 10 | `Potential leak at distributed/tensor/_dispatch.py:694 (_try_replicate_spec_for_scalar_tensor): grew 121.9 KiB over 7.168 s` | No leak finding; Python object growth judged over steps 5-10 |
| `preflight --torch --seconds 600` | 386 | No leak finding: Python object growth is judged only after MemSage's own checks end, and with `--seconds` they lasted to the end of the window | not run |
| `run --torch` | 6,000 | `POTENTIAL MEMORY LEAK DETECTED (3 suspects)`, #1 at `_dispatch.py:694` | No suspect, but the leak check is inconclusive: one of its two growth windows has no usable counts |

So the default `preflight --torch` separates the bug from the fix: the leak on 2.11.0, nothing on
2.13.0. `run --torch` names the bug's site, but its control result is inconclusive rather than clean.
Under `--torch` the training loop runs much slower (386 steps in 600 s, against about 5,200 under
plain `preflight`). For this leak, use `preflight --torch` in its default form, plain `preflight`, or
`run --torch`.

`preflight --torch`, default form:

```text
preflight: WARN
  Model bound automatically: FSDPSequential and AdamW (custom loop).
  [warn] Requested optimizations that did not run
      torch.optim.adamw.AdamW was requested with fused=True: its steps ran aten::_foreach_add_ (4 calls) and no fused operator.
      Checked over 5 steps (2.8 s).
      -> Check that fused=True or foreach=True is still set in every parameter group, and that nothing replaced the optimizer's step.
      note: torch 2.11.0+cu130 was observed, but the check was tested with torch 2.14.
  Potential leak at distributed/tensor/_dispatch.py:694 (_try_replicate_spec_for_scalar_tensor): grew 121.9 KiB over
  7.168 s (pid <pid>)
  Potential leak at <string>:1 (<lambda>): grew 28.1 KiB over 7.168 s (pid <pid>)
  [pass] GPU memory outside the PyTorch allocator
```

`run --torch`, rank 0:

```text
NO SUSTAINED GROWTH  outside-allocator memory not judged (no target process sample)
No sustained CUDA growth over steps 3-6,001
...
Suspect #1  [GROWING SITE]  OpDispatcher._try_replicate_spec_for_scalar_tensor (.../site-packages/torch/distributed/tensor/_dispatch.py:694)
  Evidence      : potential leak at
                  OpDispatcher._try_replicate_spec_for_scalar_tensor (.../site-packages/
                  torch/distributed/tensor/_dispatch.py:694); in 3 growth
                  windows
  Window 1      : 6.4 MiB not freed of 11.1 MiB allocated; 58% of its first-half
                  bytes kept (cut: deadline)
  Window 2      : 5.8 MiB not freed of 10.0 MiB allocated; 58% of its first-half
                  bytes kept (cut: deadline)
  Window 3      : 5.0 MiB not freed of 8.6 MiB allocated; 58% of its first-half
                  bytes kept (cut: deadline)
  ...
Suspect #2  [GROWING SITE]  OpDispatcher._try_replicate_spec_for_scalar_tensor (.../site-packages/torch/distributed/tensor/_dispatch.py:692)
  ...
Suspect #3  [GROWING SITE]  <lambda> (<string>:1)
  ...
Status: POTENTIAL MEMORY LEAK DETECTED (3 suspects)
```

Key lines:

- `Potential leak at distributed/tensor/_dispatch.py:694`: the upstream trigger site, found in 10 steps.
- `Suspect #1 [GROWING SITE] OpDispatcher._try_replicate_spec_for_scalar_tensor`: the same site in `run --torch`, growing in all 3 windows.
- `No sustained CUDA growth over steps 3-6,001`: the leak is in host memory, not GPU memory.
- `[warn] Requested optimizations that did not run`: fused AdamW ran foreach, a separate observation.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.12.8, PyTorch 2.11.0+cu130, NVIDIA RTX PRO 4500 Blackwell. The capture rendered afterwards with `memsage report`. This is the default `--torch` form (10 steps), launched with `torchrun`, one process.

```text
preflight: WARN
  Model bound automatically: FSDPSequential and AdamW (custom loop).
  [warn] Requested optimizations that did not run
      torch.optim.adamw.AdamW was requested with fused=True: its steps ran aten::_foreach_add_ (4 calls) and no fused operator.
      Checked over 5 steps (3.3 s).
      -> Check that fused=True or foreach=True is still set in every parameter group, and that nothing replaced the optimizer's step.
      note: torch 2.11.0+cu130 was observed, but the check was tested with torch 2.14.
  Potential leak at distributed/tensor/_dispatch.py:694 (_try_replicate_spec_for_scalar_tensor): grew 121.9 KiB over
  6.359 s (pid 997371)
  Potential leak at <string>:1 (<lambda>): grew 28.1 KiB over 6.359 s (pid 997371)
  [pass] GPU memory outside the PyTorch allocator
      No growth in GPU memory the ledger observed outside the PyTorch allocator (families: context, host, linear; 1 device(s) over 1 rank(s); IPC imports and VMM imports not judged: no such call observed), as of step 5.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcublas.so.13 16.3 MiB.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (3.3 s).
      note: IPC imports were not judged: no IPC call was observed in a process with a step window (workers that never bind, such as torch.multiprocessing children, are not observed).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (3.3 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.34 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Losses, gradients and parameter updates with no learning signal

memsage · torch preflight · snapshot · process-997347-18f3aaeeebeb · overhead not measured
────────────────────────────────────────────────────────────────────────────
UNAVAILABLE  capture unavailable
No GPU training capture (segmented_spool_uncertified)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  No per-device GPU peak was recorded.

NEXT
  → HTML report
    memsage report <capture>/<host>.4a3194dc2fe8 --html report.html
    machine-readable: memsage report <capture>/<host>.4a3194dc2fe8 --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

memsage · torch preflight · snapshot · rank 0 · <host> · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

IMPACT
  GPU growth      none seen         10 steps watched

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      57.9 MiB          tracked peak 57.4 MiB at step 1 in optimizer; this run's optimizer: AdamW fused
                                    (configured); by category below, from step 1's startup peak; the peak is the highest
                                    bytes at an analysed point on this device; devices are never summed
    INTERMEDIATE  20.1 MiB          35% of the tracked peak
    ACTIVATION    18.9 MiB          33% of the tracked peak
    AUTOGRAD      18.2 MiB          32% of the tracked peak
    call site     10.0 MiB          DefaultAllocMixin.allocate:59; AUTOGRAD; 17% of the tracked peak; from step 1's
                                    startup peak
    call site     10.0 MiB          Adam._init_group:178 (torch) <- step:56 <- <module>:66 <- <module>:21; INTERMEDIATE;
                                    17% of the tracked peak
    call site     10.0 MiB          Adam._init_group:182 (torch) <- step:56 <- <module>:66 <- <module>:21; INTERMEDIATE;
                                    17% of the tracked peak
    call site     10.0 MiB          FSDPParam._init_sharded_param:390 (torch) <- <module>:37 <- <module>:21; ACTIVATION;
                                    17% of the tracked peak
    call site     9.1 MiB           Linear.forward:134 (torch) <- step:54 <- <module>:66 <- <module>:21; ACTIVATION; 16%
                                    of the tracked peak
    call site     8.1 MiB           AddmmBackward0 ← Linear.forward:134 (torch) <- step:54 <- <module>:66 <-
                                    <module>:21; AUTOGRAD; 14% of the tracked peak
  cuda:0 outside the step
                  19.6 MiB          tracked requested bytes, not in the step peaks; setup 19.6 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 57.4 MiB, is not setup's)
  optimizer       AdamW fused (configured)
                                    configuration, not what executed
  FSDP2 policy    param_dtype not set, reduce_dtype not set, mesh 1
                                    40 units

EVIDENCE  observed
  allocation site step 1 · pytorch-fsdp2-dtensorspec-leak/workloads/w1_train.py:56 in step, allocated by
                  aten::zeros_like
                  20.1 MiB (partial: partial from arming)
                                    160 blocks, most often 256 KiB (80 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  3 more recorded entries with --verbose

NEXT
  → HTML report
    memsage report <capture>/<host>.4a3194dc2fe8 --html report.html
    machine-readable: memsage report <capture>/<host>.4a3194dc2fe8 --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Configuration bytes, read at close: step limit, after step 5
  trainable parameters, sharded on cuda:0: not measured (80 tensors), partial: sharded parameters (DeepSpeed, FSDP or DTensor) whose bytes are not read
    of which outside the bound optimizers: none
  frozen parameters: not read, partial: sharded parameters (DeepSpeed, FSDP or DTensor) whose bytes are not read
  gradients on frozen parameters: none
  optimizer state, trainable members on cuda:0: 320 B read (240 tensors), partial: sharded parameters (DeepSpeed, FSDP or DTensor) whose bytes are not read
  storage bytes per device, each counted once; read in 0.00 s (sort 0.00 s), 400 items

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
    997347   997342 root      5.7 MiB    5.6 MiB  complete  -m --standalone --nproc_per_node=1 .../diagnosis_w1.py
    997371   997347 exec    389.3 MiB  370.7 MiB  complete  leak/pytor...
c10 CPU and pinned allocations are also present in the host stream

analyses of pid 997347 (root):
=== MemSage holders ===
Coverage: complete
int  (734 of 734 proven, allocated at lib/python3.12/dis.py:462 in _get_instructions_bytes)
  Holder        : Positions[*] -> Instruction[*]
Instruction  (559 of 559 proven, allocated at <string>:1 in <lambda>)
  Holder        : list[*] -> _Analysis.ins
Positions  (559 of 559 proven, allocated at <string>:1 in <lambda>)
  No root       : nothing the walk can read holds it; highest: Instruction[*] ->
                  Positions
  Holder        : Instruction[*] -> list[*]
list  (367 of 367 proven, allocated at memsage/preflight/liveness.py:199 in _build)
  Holder        : list[*] -> _Analysis.succ
list  (367 of 367 proven, allocated at memsage/preflight/liveness.py:181 in _build)
  Holder        : list[*] -> _Analysis.normal
int  (367 of 367 proven, allocated at lib/python3.12/dis.py:626 in _unpack_opargs)
  Holder        : Instruction[*] -> list[*]
                : list[*] -> _Analysis.offsets
str  (1 of 1 proven, allocated at lib/python3.12/dis.py:389 in _get_const_info)
  Holder        : Instruction[*] -> list[*]

=== MemSage holders ===
Coverage: complete
When: mid-run, at 10.1 s, over the completed growth window's survivors
str  (3827 of 3827 proven, allocated at lib/python3.12/linecache.py:139 in updatecache)
  Root          : linecache.cache
                : via dict.cache -> dict.<path> -> tuple[*] -> list[*] -> str
                : 7 of 8 climbed
  Root          : linecache.cache
                : via dict.cache -> dict.<path> -> tuple[*] -> list[*] -> str
                : 1 of 8 climbed
  Holder        : list[*] -> tuple[*]
Instruction  (56 of 56 proven, allocated at <string>:1 in <lambda>)
  Holder        : list[*] -> _Analysis.ins
Positions  (56 of 56 proven, allocated at <string>:1 in <lambda>)
  No root       : nothing the walk can read holds it; highest: Instruction[*] ->
                  Positions
  Holder        : Instruction[*] -> list[*]
list  (28 of 28 proven, allocated at memsage/preflight/liveness.py:181 in _build)
  Holder        : list[*] -> _Analysis.normal
list  (28 of 28 proven, allocated at memsage/preflight/liveness.py:199 in _build)
  Holder        : list[*] -> _Analysis.succ
int  (28 of 28 proven, allocated at lib/python3.12/dis.py:462 in _get_instructions_bytes)
  Holder        : Positions[*] -> Instruction[*]
str  (1 of 1 proven, allocated at lib/python3.12/dis.py:389 in _get_const_info)
  Holder        : Instruction[*] -> list[*]
host-memory analyses of pid 997347 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention; memsage report --verbose
host-memory analyses of pid 997371 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention, holders, holders; memsage report --verbose

=== MemSage native memory growth (pid 997371) ===
(code locations, native code or the Python function that allocated
 Python objects, whose live bytes rose by at least 4.0 KiB in at least half
 of the steps after step 2 (a Python function's after step 5, after MemSage's checks)
 and in one of the last 2; the memory may still be in use)
Potential leak at distributed/tensor/_dispatch.py:694 (_try_replicate_spec_for_scalar_tensor)
  grew 121.9 KiB over 6.359 s; 243.9 KiB live in 4,003 allocations at its highest point
  Python objects allocated in this function; Python caller: pytorch-fsdp2-dtensorspec-leak/workloads/w1_train.py:56 (step)
Potential leak at <string>:1 (<lambda>)
  grew 28.1 KiB over 6.359 s; 57.1 KiB live in 813 allocations at its highest point
  Python objects allocated in this function; Python caller: pytorch-fsdp2-dtensorspec-leak/workloads/w1_train.py:56 (step)
19.0 MiB more grew in stacks with no code to charge (only the C and C++
 runtimes, Python, PyTorch, the CUDA driver or unreadable frames): not judged
```

### How MemSage points to the problem

The reports show host memory growing steadily during training, allocated in PyTorch's DTensor
dispatcher at `_try_replicate_spec_for_scalar_tensor`, millions of small allocations called from the
optimizer step. That function builds a new `OpSchema` and `DTensorSpec` for the step-count scalar of
each parameter, so the user learns that per-step DTensor metadata created for the fused optimizer is
never released. It narrows the search to the fused-AdamW dispatch path; switching to foreach AdamW or
upgrading to torch 2.13.0 (which contains PR #181792) avoids it. The leaked C++ reference itself is
not shown.

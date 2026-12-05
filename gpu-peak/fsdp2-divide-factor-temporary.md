# PyTorch FSDP2: a world-size-1 gradient division allocates a full-size temporary

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130 (FSDP2, `fully_shard`), Triton 3.8.0, NCCL 2.30.7 |
| Upstream report | [pytorch/pytorch#195732](https://github.com/pytorch/pytorch/issues/195732), open; fix proposed in the issue, no PR. Observed on Ascend NPU (16 devices, DeepSeek-V4); CUDA not reported |
| Fix / control | The issue's proposed fix, `torch.div(reduce_scatter_input, gradient_divide_factor, out=reduce_output)`, applied at run time |
| MemSage status | Reported |

### Summary

When an FSDP2 reduce-scatter group has world size 1, `foreach_reduce()` skips the collective and
copies the gradients into the reduce output. With a gradient divide factor the division is out of
place, so a third buffer as large as the whole group's gradients exists next to the reduce input and
output at the backward peak. With 1 GiB of gradients in one group the peak is 4,162.0 MiB against
3,142.0 MiB with the issue's fix. Nothing is retained: the temporary is freed when the line returns.

### Root cause

In `torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py` (2.14.1), `foreach_reduce()` allocates
`reduce_scatter_input` and `reduce_output`, both the size of the group's gradients. A world-size-1
group then runs (line 629):

```python
reduce_output.copy_(reduce_scatter_input / gradient_divide_factor)
```

The division creates a new full-size tensor before the copy. `torch.div(..., out=reduce_output)`
computes the same values in place. The line is unchanged in 2.14.1.

### Reproduction

- The issue has no script. The workload: four fp32 `Linear(8192, 8192, bias=False)` layers (1 GiB of
  parameters and gradients) as one `fully_shard` group on a one-rank NCCL mesh, so one reduce carries
  all of them; fixed (64, 8192) input, `mean()` loss, SGD, 8 steps,
  `model.set_gradient_divide_factor(2.0)`.
- Bug: stock torch 2.14.1. Control: the same function with line 629 replaced by the issue's fix.
  Both compute identical gradients in every step.
- Deviation: one CUDA GPU and one rank instead of 16 Ascend NPUs; the reported condition, a
  reduce-scatter group of world size 1, is given directly by the one-rank mesh.
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB). Runtime: CPython 3.12.15.

### Measured impact

Without MemSage, identical in every launch:

| | bug | control (issue's fix) |
|---|---|---|
| peak allocated | 4,364,174,336 B (4,162.0 MiB) | 3,294,627,328 B (3,142.0 MiB) |
| peak reserved | 6,402 MiB | 5,378 MiB |
| allocated before step 1 / steps 2-8 | 1,075,838,976 B / 1,142,947,840 B | same |

The difference, 1,069,547,008 B (1,020.0 MiB), is the group's 1 GiB of gradients less 4 MiB of slack
in where each peak falls. The fix brings the peak to the level measured without a divide factor.

### Limitations

- One synthetic model, one dtype (fp32), one CUDA GPU and one rank, one host, one torch version.
- The control is the fix proposed in the issue, applied at run time; not a merged PyTorch fix.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported the exact GPU peak, 4,162.0 MiB, in backward, and showed
the line the issue names, `foreach_reduce:629`, as a site of its own: 1,024.0 MiB TEMPORARY, the size
of the temporary. It gives no warning that the peak is too high.

`memsage preflight --torch --steps 8` (2026-12-05) reports the same peak and site, `foreach_reduce:629`, 1,024.0 MiB TEMPORARY, and sees no GPU growth over the 8 steps; like `run`, it gives no finding about the divide temporary. It warns about a different, real duplicate in the same program: *FSDP2 parameters held twice by an unshard copy*, 1,024.0 MiB over the 4 parameters. The model is one `fully_shard` group on a one-rank mesh, so each shard is already the whole parameter, and FSDP2 still copies it at unshard ([pytorch/pytorch#201858](https://github.com/pytorch/pytorch/issues/201858), the bug of [fsdp2-replicate-unshard-copy](fsdp2-replicate-unshard-copy.md)). The report's own verdict is `NO VERDICT fixed --steps window`, as for any fixed step window.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25; `memsage preflight --torch
--steps 8` on the bug program, one launch, 2026-12-05 (below).

| | |
|---|---|
| MemSage build | MemScope analysis and deep provider |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0, NCCL 2.30.7 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch` on the bug program, one launch, 2026-11-25. The
text below is `memsage report` on that capture.

```text
memsage · torch · overhead not measured   collector 25.0 ms CPU/s, peak RSS 78.9 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       2,019.1 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        4,162.0 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  4,162.0 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   6,402.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  4,162.0 MiB       tracked requested bytes; step 1 in backward; steady 4,162.0 MiB in backward (steps
                                    2-3), 0 MiB; startup 4,162.0 MiB in backward; batches during step 1 unknown (no
                                    batch from a DataLoader was seen)
    TEMPORARY     2,048.0 MiB       49% of the peak
    AUTOGRAD      1,056.0 MiB       25% of the peak
    ACTIVATION    802.0 MiB         19% of the peak
    INPUT         256.0 MiB         6% of the peak
    call site     2,048.0 MiB       DefaultAllocMixin.allocate:59; AUTOGRAD 1,024.0 MiB + TEMPORARY 1,024.0 MiB; 49% of
                                    the peak; from step 1's startup peak
    call site     1,024.0 MiB       FSDPParam._init_sharded_param:340 (torch) <- run:78 <- run:71 <- main:115;
                                    ACTIVATION 768.0 MiB + INPUT 256.0 MiB; 25% of the peak
    call site     1,024.0 MiB       foreach_reduce:629; TEMPORARY; 25% of the peak
    other sites   66.0 MiB          2% of the peak
  cuda:0 allocator at peak
                  6,402.0 MiB       reserved; read at the boundary after step 1; allocated 2,114.0 MiB, active 2,114.0
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 4,288.0 MiB:
                                    190.0 MiB in split blocks, 4,098.0 MiB other; outside the allocator unavailable (no
                                    target process sample)
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  2,090.0 MiB       tracked requested bytes, not in the step peaks; setup 2,090.0 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 4,162.0 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 56 entries in 4 sequences (matched by order); step 1 -> 2 match
                                    confidence 88.9%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `GPU peak 4,162.0 MiB` and `step 1 in backward`: the exact peak and its phase.
- `call site 1,024.0 MiB foreach_reduce:629; TEMPORARY`: the out-of-place division, the full size of
  the group's gradients.
- `call site 2,048.0 MiB DefaultAllocMixin.allocate:59`: FSDP's reduce input and output beside it.

### memsage preflight report

`memsage preflight --torch --steps 8`, bug program, 2026-12-05, one process. Earlier MemSage builds could not analyse an FSDP2 rank in this mode: FSDP2's parameters are DTensors, which the capture now reads through their local shard.

| | |
|---|---|
| MemSage build | MemScope analysis and deep provider, built with CUDA 13.0 |
| Python | CPython 3.12.8 |
| PyTorch | 2.14.1+cu130 |
| Libraries | NCCL 2.30.7 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.112.07 |

```text
preflight: WARN
  Model bound automatically: FSDPSequential and SGD (custom loop).
  [warn] FSDP2 parameters held twice by an unshard copy
      1,024.0 MiB of FSDP2 parameters held twice when backward starts: 4 parameters whose shard is already the whole parameter (a shard group of size 1), copied by FSDP's unshard into a new buffer with the same dtype and device (`0.weight`, 256.0 MiB; `1.weight`, 256.0 MiB; `2.weight`, 256.0 MiB; …).
      -> FSDP2 copies a shard at every unshard even when the shard is the whole parameter (PyTorch issue #201858). With one rank, run the model unwrapped, or with `DistributedDataParallel` in place of `replicate()`. Under `fully_shard`, a shard group of size 1 does not shard: shard over more ranks, or drop the wrapper on that dimension.
  [pass] GPU memory outside the PyTorch allocator
      No growth in GPU memory the ledger observed outside the PyTorch allocator (families: context, host, linear; 1 device(s) over 1 rank(s); IPC imports and VMM imports not judged: no such call observed), as of step 8.
      Outside the allocator at step 8, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcublas.so.13 16.3 MiB.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 8 steps (1.6 s).
      note: IPC imports were not judged: no IPC call was observed in a process with a step window (workers that never bind, such as torch.multiprocessing children, are not observed).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 8 steps (1.6 s).
      note: MemSage ran a garbage collection at every step boundary of the window (8 in all, 0.50 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Losses, gradients and parameter updates with no learning signal

────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

IMPACT
  GPU growth      none seen         8 steps watched

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      4,162.0 MiB       tracked peak 4,162.0 MiB at step 1 in backward; by category below, from step 1's
                                    startup peak; the peak is the highest bytes at an analysed point on this device;
                                    devices are never summed
    TEMPORARY     2,048.0 MiB       49% of the tracked peak
    AUTOGRAD      1,056.0 MiB       25% of the tracked peak
    ACTIVATION    802.0 MiB         19% of the tracked peak
    INPUT         256.0 MiB         6% of the tracked peak
    call site     2,048.0 MiB       DefaultAllocMixin.allocate:59; AUTOGRAD 1,024.0 MiB + TEMPORARY 1,024.0 MiB; 49% of
                                    the tracked peak; from step 1's startup peak
    call site     1,024.0 MiB       foreach_reduce:629; TEMPORARY; 25% of the tracked peak
    call site     1,024.0 MiB       FSDPParam._init_sharded_param:340 (torch) <- run:78 <- run:71 <- main:115;
                                    ACTIVATION 768.0 MiB + INPUT 256.0 MiB; 25% of the tracked peak
    other sites   66.0 MiB          2% of the tracked peak
  cuda:0 outside the step
                  2,090.0 MiB       tracked requested bytes, not in the step peaks; setup 2,090.0 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 4,162.0 MiB, is not setup's)
  optimizer       SGD foreach (inferred)
                                    configuration, not what executed
  FSDP2 policy    param_dtype not set, reduce_dtype not set, mesh 1
                                    1 units

EVIDENCE  observed
  allocation site step 1 · no Python frame, allocated by aten::empty
                  1,024.0 MiB (partial: partial from arming)
                                    1 × 1,024.0 MiB; allocated since the recording started before the first optimizer
                                    step, still live at the step-1 optimizer post-hook, process-wide; partial from
                                    arming
  5 more recorded entries with --verbose

NEXT
  → HTML report
    memsage report <capture> --html report.html
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>
```

Key lines:

- `[warn] FSDP2 parameters held twice by an unshard copy`: 1,024.0 MiB, the 4 parameters copied by FSDP2's one-rank unshard. A real duplicate, but a different bug from this case's divide temporary.
- `GPU growth none seen 8 steps watched`: the growth check ran over the whole window and found none.
- `GPU 0 peak 4,162.0 MiB` at step 1 in backward, the same peak `run` reports.
- `call site 1,024.0 MiB foreach_reduce:629; TEMPORARY`: the temporary the issue names.

### How MemSage points to the problem

The report names one line of FSDP2's `foreach_reduce` as holding 1 GiB of temporary memory at the
backward peak, the full size of the group's gradients, next to the 2 GiB of reduce buffers. A user who
opens that line finds `reduce_output.copy_(reduce_scatter_input / gradient_divide_factor)`, an
out-of-place division into a new full-size tensor, and the fix follows directly: divide into
`reduce_output` with `out=`, which removes the site and lowers the peak by 1,020 MiB.

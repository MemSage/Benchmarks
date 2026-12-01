# PyTorch FSDP2: `replicate()` copies every parameter at unshard

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130 (FSDP2 `replicate()`, `torch.distributed._composable.replicate_with_fsdp`) |
| Upstream report | [pytorch/pytorch#201858](https://github.com/pytorch/pytorch/issues/201858), open; a maintainer confirms it is valid |
| Fix / control | Draft [PR #202031](https://github.com/pytorch/pytorch/pull/202031), open and unmerged (it does not apply to 2.14.1). The control is the unwrapped model, which is what `replicate()` over one rank becomes with that fix |
| MemSage status | Reported |

### Summary

FSDP2's `replicate()` needs no all-gather: every rank already holds the whole parameter. Its unshard
path still allocates a new buffer and copies each parameter into it, even with one rank and no dtype
cast. The copies live from the forward unshard until they are resharded in backward, so the
parameters take twice their memory at the backward peak. In the reproduction the peak is
2,560.0 MiB against 2,048.0 MiB unwrapped: the 512 MiB difference is exactly the parameter bytes.
Nothing is retained after the step.

### Root cause

At unshard, `FSDPParam` allocates all-gather output buffers (`FSDPParam.init_all_gather_outputs`) and
copies the stored parameter into them, even when the shard is already the whole parameter. The
issue shows, by patching `FSDPParam.init_unsharded_param`, that the all-gather output has its own
storage with values equal to the stored parameter. PR #202031 makes unsharded parameters view their
shards when the shard is the whole parameter, and adds a test that each `unsharded_param` shares the
storage of `_sharded_param_data`.

### Reproduction

- Model: eight fp32 `Linear(4096, 4096, bias=False)` layers (512 MiB of parameters), trained on a
  fixed (8192, 4096) input with `mean()` loss and SGD for 8 steps, in a one-rank gloo group on one GPU.
- Bug: `replicate(layer, mesh=mesh)` for every layer, then `replicate(model, mesh=mesh)`, on a one-rank
  CUDA mesh (the way `fully_shard` is applied). After the first forward, PR #202031's own check
  holds for the bug: none of the 8 FSDP parameters views its shard.
- Control: the same model without the wrapper. At one rank `replicate()` does no communication, so the
  control computes the same training.
- Deviations: the issue's script is CPU, two ranks and one `Linear`; this reproduction uses CUDA, one
  rank, 8 layers and a training loop. The control is the unwrapped model, not a fixed PyTorch.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, Triton 3.8.0,
  CPython 3.12.15.

### Measured impact

Measured without MemSage; identical bytes in every launch (3 per variant).

| | Bug (`replicate()`) | Control (unwrapped) |
|---|---|---|
| Peak allocated | 2,684,355,584 B (2,560.0 MiB) | 2,147,484,672 B (2,048.0 MiB) |
| Peak reserved | 3,074 MiB | 2,050 MiB |
| Allocated by forward, steps 2-8 | 1,610,612,736 B (1,536 MiB) | 1,073,741,824 B (1,024 MiB) |
| Allocated before steps 2-8 | 738,197,504 B | 738,197,504 B |

Both differences are 536,870,912 B (512 MiB), the parameter bytes.

### Limitations

- At one rank `replicate()` should be the identity, which makes the unwrapped model an exact control;
  at two ranks it would not be.
- One synthetic model, one dtype (fp32), one host, one torch version.
- The runs were on a shared machine with other jobs on the GPU.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` measured the exact peak, 2,560.0 MiB, placed it in backward, and
listed FSDP's unshard copy as a call site of its own: `FSDPParam.init_all_gather_outputs:841`,
512.0 MiB, which is the size of all the parameters. It raises no finding (`NO SUSTAINED GROWTH`): it
names where the memory is, not that the copy is redundant.

### How it was run

`memsage run --torch` on the bug, one launch, 2026-11-25, then `memsage report` on the capture.
`memsage preflight` was not run. An earlier verification on 2026-11-10 (build `95c86a8d`, three
launches) gave the same peak and phase, but charged the copies to the user's forward line (`run:71`)
rather than to FSDP.

| | |
|---|---|
| MemSage build | `30fe9325` (1.0.0, MemScope analysis) |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch` on build `30fe9325`, launched 2026-11-25; the text is `memsage report --color never <capture>` on that capture (paths shortened).

```text
memsage · torch · overhead not measured   collector 22.2 ms CPU/s, peak RSS 78.9 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       1,488.8 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        2,560.0 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  2,560.0 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   3,074.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  2,560.0 MiB       tracked requested bytes; step 1 in backward; steady 2,560.0 MiB in backward (steps
                                    2-3), 0 MiB; startup 2,560.0 MiB in backward; batches during step 1 unknown (no
                                    batch from a DataLoader was seen)
    ACTIVATION    1,504.0 MiB       59% of the peak
    INPUT         704.0 MiB         27% of the peak
    INTERMEDIATE  320.0 MiB         12% of the peak
    AUTOGRAD      32.0 MiB          1% of the peak
    call site     1,056.0 MiB       Linear.forward:134 (torch) <- run:71 <- run:71 <- main:115; ACTIVATION; 41% of the
                                    peak; from step 1's startup peak
    call site     512.0 MiB         FSDPParam.init_all_gather_outputs:841 (torch) <- run:71 <- run:71 <- main:115;
                                    ACTIVATION 448.0 MiB + INPUT 64.0 MiB; 20% of the peak
    call site     512.0 MiB         FSDPParam._init_sharded_param:340 (torch) <- run:63 <- run:71 <- main:115; INPUT;
                                    20% of the peak
    call site     224.0 MiB         MmBackward0 ← Linear.forward:134 (torch) <- run:71 <- run:71 <- main:115;
                                    INTERMEDIATE 192.0 MiB + AUTOGRAD 32.0 MiB; 9% of the peak
    call site     128.0 MiB         run:66 <- run:71 <- main:115; INPUT; 5% of the peak
    other sites   128.0 MiB         5% of the peak
  cuda:0 allocator at peak
                  3,074.0 MiB       reserved; read at the boundary after step 1; allocated 1,216.0 MiB, active 1,216.0
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 1,858.0 MiB:
                                    0 MiB in split blocks, 1,858.0 MiB other; outside the PyTorch allocator ~394.0 MiB
                                    (target-process NVML, sampled 0.1 s later)
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  2,208.0 MiB       tracked requested bytes, not in the step peaks; setup 2,208.0 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 2,560.0 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 79 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 98.4%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `GPU peak        2,560.0 MiB`: the exact peak, equal to `torch.cuda.max_memory_allocated()`.
- `step 1 in backward`: the peak is in backward, when the unsharded parameters are in use.
- `call site     512.0 MiB         FSDPParam.init_all_gather_outputs:841`: FSDP's unshard buffer, the size of all the parameters.
- `call site     512.0 MiB         FSDPParam._init_sharded_param:340`: the sharded parameters themselves; the two equal sites show a second, full copy of the parameters.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report puts the backward peak next to a 512.0 MiB site inside FSDP's unshard,
`FSDPParam.init_all_gather_outputs`, of the same size as the sharded parameters
(`FSDPParam._init_sharded_param`, 512.0 MiB). A user who knows the model has 512 MiB of parameters sees
that FSDP allocates a second, parameter-sized buffer at unshard, although `replicate()` has nothing to
gather. That leads straight to the question the upstream fix answers: the unsharded parameter should
be a view of the shard, not a copy.

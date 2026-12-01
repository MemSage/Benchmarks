# Megatron-LM: fp16 Adam moments raise the optimizer step's peak above fp32 moments

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | Megatron-LM `d2b0e35`, TransformerEngine 2.20.2 (`FusedAdam`), PyTorch 2.14.1+cu130 |
| Upstream report | [NVIDIA/Megatron-LM#1477](https://github.com/NVIDIA/Megatron-LM/issues/1477), open (closed by the stale bot, reopened 2025-07-28); a contributor calls the fp32 temporaries expected |
| Fix / control | No fix. The control is the report's own comparison: fp32 moments, otherwise the same flags |
| MemSage status | Reported |

### Summary

With Megatron-LM's precision-aware optimizer and fp16 Adam moments (`--exp-avg-dtype fp16
--exp-avg-sq-dtype fp16`), TransformerEngine's `FusedAdam.step()` upcasts every fp16 moment of the
parameter group to fp32 and keeps all the copies until its multi-tensor kernel has run. The step's
peak is then higher than with fp32 moments, although the fp16 moments are half the size. In the
reproduction the peak is 10,446.5 MiB against 9,136.7 MiB with fp32 moments, 1.143 times, the same
ratio as the report's 56.0 / 49.0 GiB. The copies are freed when the step returns.

### Root cause

In TransformerEngine 2.20.2, `FusedAdam.step()` calls `get_unscaled_state()`, which returns `.float()`
of every fp16 state of the whole parameter group, and keeps the fp32 copies in `unscaled_lists` until
after the multi-tensor kernel. For both moments that is 2 x 4 B per parameter element at once. The
distributed optimizer's shards are per parameter here, so the copy is many allocations that add up to
the report's figure rather than one flat buffer.

### Reproduction

- Megatron-LM's own `pretrain_gpt.py`, 8 iterations on mock data, one process at world size 1 (the
  environment `torchrun --standalone` would set, without the launcher).
- Model: GPT, 8 layers, hidden 2048, 16 heads, SwiGLU FFN 5632, RMSNorm, RoPE, untied embeddings,
  vocabulary 32000, sequence 1024, micro and global batch 1: 542,320,640 parameters. `--bf16
  --use-distributed-optimizer --use-precision-aware-optimizer` (TE `FusedAdam`),
  `--no-gradient-accumulation-fusion`, `--num-workers 0`, `--seed 1234`.
- Bug: `--exp-avg-dtype fp16 --exp-avg-sq-dtype fp16`. Control: fp32 moments (the default).
- Deviations: the report used TE 2.1, torch 2.5.1, Megatron core_r0.10.0 and a larger model.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB); Megatron-LM `d2b0e35`,
  TransformerEngine 2.20.2, torch 2.14.1+cu130, Triton 3.8.0, CPython 3.12.15.

### Measured impact

Measured without MemSage; identical bytes in every launch (3 per variant).

| | Bug (fp16 moments) | Control (fp32 moments) |
|---|---|---|
| Peak allocated | 10,953,982,976 B (10,446.5 MiB) | 9,580,568,064 B (9,136.7 MiB) |
| Peak reserved | 11,093,934,080 B | 9,602,859,008 B |
| Allocated when a steady step starts its optimizer step | 6,615,417,856 B (6,309.0 MiB) | 8,780,420,608 B (8,373.7 MiB) |
| Where the peak is reached | `FusedAdam.step()` of step 2 | forward-backward of step 2 |
| Peak minus steady memory | 4,338,565,120 B = 8 x 542,320,640 | - |

The bug stores 2,169,282,560 B less state and still peaks 1,373,414,912 B (1,309.8 MiB) higher.

### Limitations

- One model (0.54 B parameters, world size 1), one host, one torch and TransformerEngine version.
- No fix exists; the control is a different configuration that stores twice the moment bytes.
- The runs were on a shared machine; launches were serialized by a GPU lock.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` measured the exact peak, 10,446.5 MiB, placed it in the optimizer
step, and named the upcast as its largest call site: `FusedAdam.get_unscaled_state:336`, 4,137.6 MiB
TEMPORARY, exactly 2 x 4 B per moment element. It gives no warning about the peak and does not say
that fp32 moments would avoid it.

### How it was run

`memsage run --torch` on the bug, one launch, 2026-11-25, in the case's own environment, then
`memsage report` on the capture. `memsage preflight` was not run. An earlier verification on
2026-11-10 (build `95c86a8d`, three launches) gave the same peak and site.

| | |
|---|---|
| MemSage build | `30fe9325` (1.0.0, MemScope analysis and deep provider) |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Megatron-LM `d2b0e35`, TransformerEngine 2.20.2 (built against CUDA 13.0), Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch` on build `30fe9325`, launched 2026-11-25; the text is `memsage report --color never <capture>` on that capture (paths shortened).

```text
memsage · torch · overhead not measured   collector 15.5 ms CPU/s, peak RSS 79.1 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (no target process sample)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       3,481.2 MiB       highest resident memory of the training process
  DataLoader      pass              worst of 1 measured: DataLoader 1, 0 workers x unavailable prefetch x 1.0 MiB per
                                    batch

GPU MEMORY
  GPU peak        10,446.5 MiB      highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  10,446.5 MiB      the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   10,580.0 MiB      allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  10,440.4 MiB      tracked requested bytes; step 1 in optimizer; steady 10,440.4 MiB in optimizer
                                    (steps 2-3), -7.63e-06 MiB; startup 10,440.4 MiB in optimizer; batches during step
                                    1: attention_mask 1x1x1024x1024 bool, tokens 1x1024 int64, labels 1x1024 int64, +2
    TEMPORARY     4,137.6 MiB       40% of the peak
    OPTIMIZER_STATE
                  3,103.2 MiB       30% of the peak
    ACTIVATION    2,133.3 MiB       20% of the peak
    PARAMETER     1,034.4 MiB       10% of the peak
    call site     4,137.6 MiB       FusedAdam.get_unscaled_state:336 <- FusedAdam.step:670 <- run.<locals>.step:91;
                                    TEMPORARY; 40% of the peak; from step 1's startup peak
    call site     2,068.8 MiB       _ParamAndGradBuffer.__init__.<locals>.allocate_grad_buffer:1273 <-
                                    _ParamAndGradBuffer.__init__:; ACTIVATION; 20% of the peak
    call site     1,034.4 MiB       FusedAdam._initialize_state:419 <- FusedAdam.initialize_state:466 <-
                                    FusedAdam.step:634; OPTIMIZER_STATE; 10% of the peak
    call site     1,034.4 MiB       FusedAdam._initialize_state:421 <- FusedAdam.initialize_state:463 <-
                                    FusedAdam.step:634; OPTIMIZER_STATE; 10% of the peak
    call site     1,034.4 MiB       FusedAdam._initialize_state:421 <- FusedAdam.initialize_state:464 <-
                                    FusedAdam.step:634; OPTIMIZER_STATE; 10% of the peak
    other sites   1,130.9 MiB       11% of the peak
  cuda:0 allocator at peak
                  10,578.0 MiB      reserved; read at the boundary after step 1; allocated 6,309.0 MiB, active 6,309.0
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 4,269.0 MiB:
                                    137.0 MiB in split blocks, 4,132.0 MiB other; outside the allocator unavailable (no
                                    target process sample)
  cuda:0 outside the allocator
                  unavailable (no target process sample)
                                    outside the allocator: not judged (no target process sample)
  cuda:0 outside the step
                  3,135.2 MiB       tracked requested bytes, not in the step peaks; setup 11.0 MiB (until the first
                                    training signal; includes step 1's forward); restore 3,135.2 MiB at step 1; setup's
                                    call sites not known (step 1's recorded peak, 10,440.4 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 2,600 entries in 2 sequences (matched by order); step 1 -> 2 match
                                    confidence 68.9%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `GPU peak        10,446.5 MiB`: the exact peak.
- `step 1 in optimizer`: the peak is in the optimizer step, not in forward or backward.
- `call site     4,137.6 MiB       FusedAdam.get_unscaled_state:336 <- FusedAdam.step:670`, `TEMPORARY; 40% of the peak`: fp32 copies of both moments made during the step (`run.<locals>.step:91` is the reproduction's measuring wrapper around `FusedAdam.step`).
- `call site     1,034.4 MiB       FusedAdam._initialize_state:419` / `:421` (three such sites, `OPTIMIZER_STATE`): the stored optimizer state, about 1 GiB each; the temporary upcast of the two fp16 moments is twice their size.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report places the peak in the optimizer step and names its largest allocation,
`FusedAdam.get_unscaled_state`, 4,137.6 MiB TEMPORARY, next to fp16 moments of about 1 GiB each. A user
sees that the fp16 moments are upcast to fp32 copies of the whole group during the step, so storing
them in fp16 does not lower the peak; the comparison to make is fp32 moments.

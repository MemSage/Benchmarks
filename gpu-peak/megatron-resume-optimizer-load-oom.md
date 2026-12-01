# Megatron-LM: resuming a `torch_dist` checkpoint allocates the optimizer state twice

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | Megatron-LM main `204867ba` (distributed optimizer, `torch_dist` checkpoints), TransformerEngine 2.20.2 (`FusedAdam`), PyTorch 2.14.1+cu130 |
| Upstream report | [NVIDIA/Megatron-LM#1746](https://github.com/NVIDIA/Megatron-LM/issues/1746); related [#2339](https://github.com/NVIDIA/Megatron-LM/issues/2339) and [#1509](https://github.com/NVIDIA/Megatron-LM/issues/1509) |
| Fix / control | [PR #7288](https://github.com/NVIDIA/Megatron-LM/pull/7288), open and unmerged; the control is its head `19a3a1b8` (that main plus only the PR's change) |
| MemSage status | Reported |

### Summary

With the distributed optimizer, Megatron-LM's `load_checkpoint()` holds extra copies of the optimizer
state while it restores it, so a model that trains and saves can run out of memory when it resumes.
In the reproduction the resume peaks at 13,833.3 MiB against 9,136.7 MiB with PR #7288: 1.51 times the
bug tree's own training peak, and 4,696.6 MiB above the fixed resume. Any GPU with between about 9.2
and 13.8 GiB free trains this model but cannot resume it on the bug tree. Nothing is retained after
the load.

### Root cause

`load_checkpoint()` calls `DistributedOptimizer.load_state_dict()` twice:

1. from `sharded_state_dict(is_loading=True)`, with the optimizer state still empty: it allocates dummy
   fp32 tensors for every state, and TE `FusedAdam.load_state_dict()` allocates every state tensor
   again while the dummies are still referenced;
2. after `dist_checkpointing.load()` has filled that state in place: the state goes through
   `FusedAdam.load_state_dict()` again, which copies it onto itself into newly allocated tensors
   (every `data_ptr()` changes; 0 of 249 state tensors kept).

PR #7288 reuses the allocated storage in both calls (249 of 249 kept).

### Reproduction

- A save run trains 2 of 10 iterations of Megatron-LM's `pretrain_gpt.py` and saves a `torch_dist`
  checkpoint (`dp_reshardable` optimizer state); the measured resume run loads it (model and
  optimizer) and trains iterations 3 to 10, 8 optimizer steps. One process at world size 1.
- Model: GPT, 8 layers, hidden 2048, 16 heads, SwiGLU FFN 5632, RMSNorm, RoPE, untied embeddings,
  vocabulary 32000, sequence 1024, micro and global batch 1: 542,320,640 parameters. `--bf16
  --use-distributed-optimizer --use-precision-aware-optimizer` (TE `FusedAdam`, fp32 moments),
  `--ckpt-format torch_dist`, `--seed 1234`.
- Bug: Megatron-LM main `204867ba`. Control: PR #7288's head `19a3a1b8`.
- Deviations: the reporter's model is 20 B parameters with PP4 DP2 on torch 2.6; this is 0.54 B on one
  GPU, so the multi-rank shape is not shown. Current main (`d2b0e35`) showed the same resume peak as
  the bug tree (13,833.3 MiB) in a triage run.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB); TransformerEngine 2.20.2,
  torch 2.14.1+cu130, Triton 3.8.0, CPython 3.12.15.

### Measured impact

Measured without MemSage; identical bytes in every launch (3 per variant).

| | Bug (`204867ba`) | Control (PR #7288) |
|---|---|---|
| Peak allocated, resumed run | 14,505,271,296 B (13,833.3 MiB) | 9,580,568,064 B (9,136.7 MiB) |
| Peak reserved | 15,848,177,664 B | 9,701,425,152 B |
| Peak during `load_checkpoint()` | 14,505,271,296 B | 9,082,087,424 B |
| 2nd `load_state_dict`: allocated before -> max after | 9,082,063,872 -> 14,505,270,272 B | 9,082,063,872 -> 9,082,087,424 B |
| Allocated after `load_checkpoint()` | 8,710,687,744 B | 8,712,784,896 B |
| Peak in training | below the load's | 9,580,568,064 B (step 2) |

### Limitations

- One model (world size 1), one optimizer configuration (precision-aware TE `FusedAdam`), one host,
  one torch and TransformerEngine version.
- The control is an unmerged PR's head.
- The save run is a separate process and is not measured.
- The runs were on a shared machine; launches were serialized by a GPU lock.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` measured the resume's exact peak, 13,833.3 MiB (13,831.3 MiB
tracked by phase), placed it before the first backward of step 1, that is during the checkpoint load
and not in training, and named the load as its owner: `FusedAdam._initialize_state:421 <-
set_scaled_state <- load_state_dict`, 8,275.2 MiB. It gives no warning and does not say the state is
allocated twice.

### How it was run

`memsage run --torch` on the bug's resume process, one launch, 2026-11-25, in the case's own
environment, then `memsage report` on the capture. The save run is a separate process and is not
observed. `memsage preflight` was not run. An earlier verification on 2026-11-10 (build `95c86a8d`,
three launches) gave the same peak, with the same allocation split into two 4,137.6 MiB sites.

| | |
|---|---|
| MemSage build | `30fe9325` (1.0.0, MemScope analysis and deep provider) |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Megatron-LM `204867ba`, TransformerEngine 2.20.2 (built against CUDA 13.0), Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch` on build `30fe9325`, launched 2026-11-25; the text is `memsage report --color never <capture>` on that capture (paths shortened).

```text
memsage · torch · overhead not measured   collector 16.9 ms CPU/s, peak RSS 79.1 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (no target process sample)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       3,164.6 MiB       highest resident memory of the training process
  DataLoader      pass              worst of 1 measured: DataLoader 1, 0 workers x unavailable prefetch x 1.0 MiB per
                                    batch

GPU MEMORY
  GPU peak        13,833.3 MiB      highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  13,833.3 MiB      the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   15,114.0 MiB      allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  13,831.3 MiB      tracked requested bytes; step 1 before the first backward; steady 9,125.7 MiB in
                                    forward (steps 2-3), +4,705.6 MiB; startup 13,831.3 MiB before the first backward;
                                    batches during step 1: attention_mask 1x1x1024x1024 bool, tokens 1x1024 int64,
                                    labels 1x1024 int64, +2
    TEMPORARY     5,524.1 MiB       40% of the peak
    OPTIMIZER_STATE
                  5,172.0 MiB       37% of the peak
    ACTIVATION    2,100.8 MiB       15% of the peak
    PARAMETER     1,034.4 MiB       7% of the peak
    call site     8,275.2 MiB       FusedAdam._initialize_state:421 <- FusedAdam.set_scaled_state:383 <-
                                    FusedAdam.load_state_dict:5; OPTIMIZER_STATE 4,137.6 MiB + TEMPORARY 4,137.6 MiB;
                                    60% of the peak; from step 1's startup peak
    call site     2,068.8 MiB       _ParamAndGradBuffer.__init__:1265 <- DistributedDataParallel.__init__:342 <-
                                    _ddp_wrap:434; ACTIVATION; 15% of the peak
    call site     2,068.8 MiB       FusedAdam._initialize_state:419 <- FusedAdam.set_scaled_state:383 <-
                                    FusedAdam.load_state_dict:5; OPTIMIZER_STATE 1,034.4 MiB + TEMPORARY 1,034.4 MiB;
                                    15% of the peak
    call site     1,034.4 MiB       _ParamAndGradBuffer.__init__:1259 <- DistributedDataParallel.__init__:342 <-
                                    _ddp_wrap:434; PARAMETER; 7% of the peak
    call site     352.2 MiB         cat_with_oom_fallback:140 <- apply_factory_merges:484 <- apply_factory_merges:495;
                                    TEMPORARY; 3% of the peak
  cuda:0 allocator at peak
                  14,362.0 MiB      reserved; read at the boundary after step 1; allocated 8,371.7 MiB, active 8,371.7
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 5,990.3 MiB:
                                    294.3 MiB in split blocks, 5,696.0 MiB other; outside the allocator unavailable (no
                                    target process sample)
  cuda:0 outside the allocator
                  unavailable (no target process sample)
                                    outside the allocator: not judged (no target process sample)
  cuda:0 outside the step
                  11,762.5 MiB      tracked requested bytes, not in the step peaks; setup 11.0 MiB (until the first
                                    training signal; includes step 1's forward); load 8,659.3 MiB at step 1; restore
                                    11,762.5 MiB at step 1, 6 times; save 8,307.2 MiB at step 1, 37 times; setup's call
                                    sites not known (step 1's recorded peak, 13,831.3 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 802 entries in 1 sequences (matched by order); step 1 -> 2 match
                                    confidence 36.0%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `GPU peak        13,833.3 MiB`: the exact peak.
- `step 1 before the first backward; steady 9,125.7 MiB in forward (steps 2-3), +4,705.6 MiB`: the peak is during the load, 4.7 GiB above every training step.
- `call site     8,275.2 MiB       FusedAdam._initialize_state:421 <- FusedAdam.set_scaled_state:383 <- FusedAdam.load_state_dict`, `OPTIMIZER_STATE 4,137.6 MiB + TEMPORARY 4,137.6 MiB`: the load allocates the optimizer state anew, half of it temporary.
- `call site     2,068.8 MiB       FusedAdam._initialize_state:419 <- ... load_state_dict`, again half `TEMPORARY`.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report shows that the run's highest memory is during the checkpoint load, before any training
step and 4.7 GiB above every training step, and that `FusedAdam.load_state_dict` allocated
8,275.2 MiB of optimizer state there, half of it marked TEMPORARY. Since the optimizer state already
exists when it is loaded, a user is led to the load path allocating state anew instead of reusing it,
which is what PR #7288 changes.

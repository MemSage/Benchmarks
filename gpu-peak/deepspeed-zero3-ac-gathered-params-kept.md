# DeepSpeed: ZeRO-3 with activation checkpointing keeps re-gathered parameters through backward

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | DeepSpeed 0.19.9 (ZeRO-3), PyTorch 2.14.1+cu130 |
| Upstream report | [deepspeedai/DeepSpeed#8481](https://github.com/deepspeedai/DeepSpeed/issues/8481), open |
| Fix / control | None merged. Fix proposals [PR #8482](https://github.com/deepspeedai/DeepSpeed/pull/8482) (head `2bf581f2`) and PR #8690 are open. The control is DeepSpeed 0.19.9 with PR #8482's diff applied at run time |
| MemSage status | Reported |

### Summary

Under ZeRO-3, a module that is called more than once per forward, wrapped in activation checkpointing,
has its parameters re-gathered by the recompute in backward and never released until backward ends.
Every block's parameters then pile up inside backward. In the reproduction the peak is 2,939.4 MiB
against 1,835.4 MiB with PR #8482: 1,104.0 MiB more, all inside backward. Memory between steps is
identical and the losses match in every step.

### Root cause

ZeRO-3 gathers a module's parameters before it runs and releases them after its last backward,
counting the backward passes still to come in `module.ds_grads_remaining`. The forward pre-hook
`_post_backward_module_hook` resets that counter to 0 on every call of the module, so a module called
twice in one forward ends at 1 instead of 2. With activation checkpointing, backward releases the
parameters after the module's first backward pass, re-gathers them for the second, and the counter
goes to -1: that release never runs. The parameters stay gathered until the epilogue at the end of
backward. PR #8482 removes the reset from the pre-hook, initialises the counter once and does not
count forwards that run inside backward (the recompute).

### Reproduction

- Model: 24 blocks of LayerNorm and an MLP (2048 -> 8192 -> 2048, no bias), 805,406,720 parameters in
  bf16. Each block calls its MLP twice (`mlp(y) + mlp(0.5 * y)`) and is wrapped in non-reentrant
  `torch.utils.checkpoint`. MLP weights frozen; LayerNorms and head train with torch AdamW.
- ZeRO-3 with `offload_param: cpu`, `stage3_param_persistence_threshold 0`,
  `stage3_max_live_parameters 1e8`, `stage3_max_reuse_distance 0`, `stage3_prefetch_bucket_size 0`.
  4,096 random bf16 tokens per step, 8 steps, world size 1.
- Bug: stock DeepSpeed 0.19.9. Control: the same with PR #8482's three hunks applied.
- Deviations from the issue (which has no complete script): world size 1 with parameters offloaded to
  CPU so that every gather is a real GPU allocation; limits scaled to the model; frozen MLP weights so
  the optimizer step does not set the peak; a synthetic model. The reentrant-checkpoint shape from one
  issue comment did not reproduce (1,227.3 MiB in both variants).
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB); DeepSpeed 0.19.9 built from its sdist
  without native ops, torch 2.14.1+cu130, Triton 3.8.0, CPython 3.12.15.

### Measured impact

Measured without MemSage; identical bytes in every launch (3 per variant).

| | Bug (stock) | Control (PR #8482) |
|---|---|---|
| Peak allocated | 3,082,165,248 B (2,939.4 MiB) | 1,924,537,344 B (1,835.4 MiB) |
| Peak reserved | 3,378 MiB | 2,002 MiB |
| Allocated at start of steps 2-8 | 1,085,633,536 B | 1,085,633,536 B |
| Allocated after backward of steps 2-8 | 1,085,634,048 B | 1,085,634,048 B |
| Losses | identical in every step | |

Difference at the peak: 1,157,627,904 B (1,104.0 MiB).

### Limitations

- One synthetic model, one dtype (bf16), world size 1 with parameter offload, one host, one torch and
  one DeepSpeed version.
- The control is an unmerged fix proposal applied at run time, not a released DeepSpeed.
- The runs were on a shared machine with other jobs on the GPU.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` measured the exact peak, 2,939.4 MiB, placed it in backward, and
named the ZeRO-3 gather as its largest call site: `NoGatherHandle.__init__:74 <- _no_gather_coalesced:913`,
1,536.0 MiB, 52% of the peak. That is where a gather of offloaded ZeRO-3 parameters allocates the full
GPU tensors, so the report shows the kept parameters and who allocated them. It raises no finding
(`NO SUSTAINED GROWTH`) and does not say the memory should have been released.

### How it was run

`memsage run --torch` on the bug, one launch, 2026-11-25, then `memsage report` on the capture.
`memsage preflight` was not run. An earlier verification on 2026-11-10 (build `95c86a8d`, three
launches) gave the same peak in backward, with the same gather site at 1,472.0 MiB.

| | |
|---|---|
| MemSage build | `30fe9325` (1.0.0, MemScope analysis) |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | DeepSpeed 0.19.9, Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch` on build `30fe9325`, launched 2026-11-25; the text is `memsage report --color never <capture>` on that capture (paths shortened).

```text
memsage · torch · overhead not measured   collector 20.6 ms CPU/s, peak RSS 79.1 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (too few points)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       3,989.7 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        2,939.4 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  2,939.4 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   3,378.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  2,938.3 MiB       tracked requested bytes; step 1 in backward; steady 2,939.1 MiB in backward (steps
                                    2-3), -0.8 MiB; startup 2,938.3 MiB in backward; batches during step 1 unknown (no
                                    batch from a DataLoader was seen)
    AUTOGRAD      1,504.0 MiB       51% of the peak
    ACTIVATION    1,353.9 MiB       46% of the peak
    INTERMEDIATE  80.0 MiB          3% of the peak
    call site     1,536.0 MiB       NoGatherHandle.__init__:74 <- _no_gather_coalesced:913 <-
                                    Init._convert_to_deepspeed_param.<loca; AUTOGRAD 1,472.0 MiB + ACTIVATION 64.0 MiB;
                                    52% of the peak; from step 1's startup peak
    call site     953.7 MiB         DeepSpeedZeroOptimizer_Stage3._setup_for_real_optimizer:782 <-
                                    DeepSpeedZeroOptimizer_Stage3.__i; ACTIVATION; 32% of the peak
    call site     160.0 MiB         LinearFunctionForZeroStage3.forward:92 <- zero3_linear_wrap:149 <-
                                    build_model.<locals>.MLP.forw; ACTIVATION; 5% of the peak
    call site     128.0 MiB         build_model.<locals>.MLP.forward:104 <- build_model.<locals>.Block.inner:115 <-
                                    LinearFunctionFo; ACTIVATION; 4% of the peak
    call site     112.0 MiB         LinearFunctionForZeroStage3.backward:126; INTERMEDIATE 80.0 MiB + AUTOGRAD 32.0 MiB;
                                    4% of the peak
    other sites   48.6 MiB          2% of the peak
  cuda:0 allocator at peak
                  3,378.0 MiB       reserved; read at the boundary after step 1; allocated 1,035.7 MiB, active 1,035.7
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 2,342.3 MiB:
                                    50.3 MiB in split blocks, 2,292.0 MiB other; outside the PyTorch allocator ~876.0
                                    MiB (target-process NVML, sampled 0.2 s later)
  cuda:0 outside the allocator
                  unavailable (too few points)
                                    outside the allocator: not judged (too few points)
  cuda:0 outside the step
                  1,546.2 MiB       tracked requested bytes, not in the step peaks; setup 1,546.2 MiB (until the first
                                    training signal; includes step 1's forward); at its end reading, 275.4 MiB of
                                    reserved memory gained while it was open was not allocated (275.4 MiB free cache;
                                    reserved 0 MiB -> 1,662.0 MiB, live back to 1,386.3 MiB): held by the allocator, not
                                    by the program; setup's call sites not known (step 1's recorded peak, 2,938.3 MiB,
                                    is not setup's)
  GPU peak baseline
                  built             built at step 2: 1,355 entries in 7 sequences (matched by order); step 1 -> 2 match
                                    confidence 85.5%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%); baseline partly dynamic: 6 entries, 0.011 MiB

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `GPU peak        2,939.4 MiB`: the exact peak.
- `step 1 in backward`: the peak is in backward, when each module's gathered parameters should already have been released after use.
- `call site     1,536.0 MiB       NoGatherHandle.__init__:74 <- _no_gather_coalesced:913`: the ZeRO-3 parameter gather, 52% of the peak; its `AUTOGRAD 1,472.0 MiB` part is the frozen MLP weights of 23 of the 24 blocks, 64 MiB each.
- `call site     953.7 MiB         DeepSpeedZeroOptimizer_Stage3._setup_for_real_optimizer:782`: the optimizer's own buffers, expected; the gather is the outlier.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report shows that, at the backward peak, the largest single site is the ZeRO-3 parameter
gather (`NoGatherHandle.__init__`), about half of the peak. Gathered parameters should be released
after each module's backward, so a user sees that the release is not happening and is led to
DeepSpeed's release accounting for modules that run more than once under checkpointing, the
`ds_grads_remaining` counter that PR #8482 fixes.

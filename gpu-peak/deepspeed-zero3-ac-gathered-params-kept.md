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
1,536.0 MiB. That is where a gather of offloaded ZeRO-3 parameters allocates the full GPU tensors, so
the report shows the kept parameters and who holds them. It gives no warning: one run does not show
that a peak is too high; the 1,104 MiB of waste is established against the PR #8482 control.

### How it was run

`memsage run --torch` on the bug, one launch, 2026-11-25. An earlier verification on 2026-11-10 with an
older build ran the bug and the control three times each.

| | 2026-11-25 run | 2026-11-10 run |
|---|---|---|
| MemSage build | `30fe9325` (1.0.0, MemScope analysis) | `95c86a8d` (1.0.0, MemScope analysis) |
| Python | CPython 3.12.15 | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 | 2.14.1+cu130 |
| Libraries | DeepSpeed 0.19.9, Triton 3.8.0 | DeepSpeed 0.19.9, Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### What MemSage reported on the bug

2026-11-25 (build `30fe9325`): exact peak 2,939.4 MiB in backward; largest site
`NoGatherHandle.__init__:74 <- _no_gather_coalesced:913`, 1,536.0 MiB.

The 2026-11-10 rendered report (build `95c86a8d`, excerpt), where the same site held 1,472.0 MiB
(the frozen MLP weights of 23 of the 24 blocks, 64 MiB each):

```text
NO SUSTAINED GROWTH
No sustained CUDA growth over steps 3-8
  GPU peak        2,939.4 MiB       highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  cuda:0 peak by phase
                  2,939.1 MiB       tracked requested bytes; step 2 in backward; steady 2,939.1 MiB in backward (steps
                                    2-3), 0 MiB; startup 2,938.3 MiB in backward; usage layer unavailable (baseline not
                                    yet active)
    call site     1,472.0 MiB       NoGatherHandle.__init__:74 <- _no_gather_coalesced:913 <-
                                    Init._convert_to_deepspeed_param.<loca; 50% of the peak; from B's peak, built from
                                    step 2
    call site     953.7 MiB         DeepSpeedZeroOptimizer_Stage3._setup_for_real_optimizer:782 <-
                                    DeepSpeedZeroOptimizer_Stage3.__i; 32% of the peak
    call site     160.0 MiB         LinearFunctionForZeroStage3.forward:92 <- zero3_linear_wrap:149 <-
                                    build_model.<locals>.MLP.forw; 5% of the peak
    call site     128.0 MiB         build_model.<locals>.MLP.forward:104 <- build_model.<locals>.Block.inner:115 <-
                                    LinearFunctionFo; 4% of the peak
    call site     32.0 MiB          LinearFunctionForZeroStage3.backward:126; 1% of the peak
    other sites   193.4 MiB         7% of the peak
```

### How MemSage points to the problem

The report shows that, at the backward peak, the largest single holder is the ZeRO-3 parameter
gather (`NoGatherHandle.__init__`), about half of the peak. Gathered parameters should be released
after each module's backward, so a user sees that the release is not happening and is led to
DeepSpeed's release accounting for modules that run more than once under checkpointing, the
`ds_grads_remaining` counter that PR #8482 fixes.

### Control

Not rerun on 2026-11-25. On 2026-11-10 (build `95c86a8d`, 3 launches) MemSage reported the control's
peak exactly, 1,835.4 MiB (1,835.1 MiB tracked by phase), also in backward of step 2. Its largest site
was the optimizer setup, `_setup_for_real_optimizer:782`, 953.7 MiB (52%); the gather site was below
the listed sites. Neither report names a finding; both carry `NO SUSTAINED GROWTH`.

### What the report does and does not say

- It shows the exact peak, its phase, and that the largest share is the ZeRO-3 gather.
- It does not say that these parameters should already have been released, or that the release is
  skipped because of the miscounted `ds_grads_remaining`.
- Both variants peak in backward, so the phase does not separate them; the 1,104 MiB difference shows
  only by comparing the bug's report with the control's.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-10 | `95c86a8d` | bug and control without MemSage, 3 each | 6/6 reproduced, identical bytes |
| 2026-11-10 | `95c86a8d` | bug under `run --torch` x3 | 3/3 exact peak in backward, all 8 steps captured |
| 2026-11-10 | `95c86a8d` | control under `run --torch` x3 | 3/3 exact peak in backward, all 8 steps captured |
| 2026-11-25 | `30fe9325` | bug under `run --torch` x1 | exact peak in backward; gather site 1,536.0 MiB |

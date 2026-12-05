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

**Reported.** `memsage preflight --torch --steps 8` (2026-12-05) binds the training loop automatically
through ZeRO-3 and warns that GPU memory stayed allocated across the backward peak of step 2 after its
last observed use: 1,472.0 MiB in 46 storages of 32 MiB, each last used (as far as MemSage observed) by
`aten::matmul` in backward and released only after backward. On the control (PR #8482, run the same
way) that check has no warning about such storages. The report does not say what the storages are or
what holds them. By count and size they are consistent with the frozen MLP weights of 23 of the 24
blocks (two 32 MiB weights each), the 1,472.0 MiB that `run` attributes to the ZeRO-3 gather.

`memsage run --torch` measured the exact peak, 2,939.4 MiB, placed it in backward, and named the
ZeRO-3 gather as its largest call site: `NoGatherHandle.__init__:74 <- _no_gather_coalesced:913`,
1,536.0 MiB, 52% of the peak. That is where a gather of offloaded ZeRO-3 parameters allocates the full
GPU tensors. It raises no finding (`NO SUSTAINED GROWTH`) and does not say the memory should have been
released.

On both variants, `preflight` also warns about things that are not this bug. The same check names two
64.0 MiB `aten::gelu` outputs of the recompute, held across each step's peak (128.0 MiB; the text
report shows them as a single line giving the size of one). They are a second, smaller DeepSpeed hold, not a false positive: each is the input of the MLP's `down` projection, which DeepSpeed's `LinearFunctionForZeroStage3` saves for backward (`ctx.save_for_backward(input, weight, bias)`) whether or not the weight needs a gradient; with the weight frozen, as here, its backward does not read that input. In a CPU test with DeepSpeed 0.19.9 and frozen weights, overwriting the saved bytes with NaN after the forward left the gradients bit-identical, and with PyTorch's `F.linear` instead the output was not retained after the forward. DeepSpeed's master still saves the input unconditionally. We reported it as [deepspeedai/DeepSpeed#9233](https://github.com/deepspeedai/DeepSpeed/issues/9233), with the fix in [PR #9234](https://github.com/deepspeedai/DeepSpeed/pull/9234); see [its own case](../new-bugs/deepspeed-zero3-frozen-linear-input-kept.md). Each is 4,096 tokens x 8,192 x 2 bytes = 64 MiB; the report flags two, one for each of the block's two MLP calls. A separate check names the one-rank NCCL
communicator DeepSpeed creates at world size 1, 388.0 MiB.

### How it was run

`memsage run --torch` on the bug, one launch, 2026-11-25, then `memsage report` on the capture. An
earlier verification on 2026-11-10 (three launches) gave the same peak in backward, with the same
gather site at 1,472.0 MiB.

`memsage preflight --torch --steps 8 --seconds 600`, one launch of the bug and one of the control,
2026-12-05, on a later MemSage build (CPython 3.12.8, NCCL 2.30.7, driver 595.112.07; otherwise as
below). Earlier builds bound no model in this case, so `preflight` ran none of its model checks.

| | |
|---|---|
| MemSage build | MemScope analysis |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | DeepSpeed 0.19.9, Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch`, launched 2026-11-25; the text is `memsage report --color never <capture>` on that capture (paths shortened).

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

`memsage preflight --torch --steps 8`, bug program, 2026-12-05; the text is `memsage report --color never <capture>` on that capture, up to its NEXT section.

```text
preflight: WARN
  Model bound automatically: Net and AdamW (custom loop; found through DeepSpeed ZeRO-3, whose one sub-group's optimizer step is the training step).
  [warn] GPU memory outside the PyTorch allocator
      rank 0: 1 NCCL communicator with one rank holds 388.0 MiB of device memory on cuda:0, as of step 8: one rank has no peer, so its transport buffers are never used.
      Outside the allocator at step 8, rank 0 cuda:0: NCCL 388.0 MiB (1 communicator in the registry), libcublas.so.13 16.3 MiB.
      Where it was allocated:
        NCCL 384.0 MiB in 192 allocations at initChannel (channel.cc:44, 48, 60) <- setupChannel (init.cc:793) <- initTransportsRank (init.cc:1555)
        NCCL 4.0 MiB in 2 allocations at devCommSetup (init.cc:587, 589) <- initTransportsRank (init.cc:1690) <- ncclCommInitRankFunc (init.cc:1921)
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 8 steps (21.5 s).
      Not checked: GPU memory outside the PyTorch allocator — some step boundaries had no complete, validated ledger snapshot, so the judged steps have gaps.
      Not checked: GPU memory outside the PyTorch allocator — a PyTorch allocator segment matched no driver allocation the ledger saw.
      -> Use an NCCL release with NVIDIA/nccl 75cf8f6f (one-rank communicators made cheap), or avoid NCCL for one-rank groups: skip their collectives, or create them with backend='gloo'. With NCCL_CUMEM_ENABLE=0 (or wherever cuMem is unavailable) NCCL also allocates its 512 MiB NET proxy pool for them.
  [warn] GPU memory held across a peak after its last use
      1,600.0 MiB of GPU memory stayed allocated across the peak of step 2 (2,939.1 MiB) after its last observed use:
  1,472.0 MiB in 46 storages (the largest 32.0 MiB), each last used by aten::matmul in backward of step 2; each released outside forward, backward and the optimizer step of step 2; allocated by aten::_to_copy (7 times)
  64.0 MiB, last used by LinearFunctionForZeroStage3 in the forward recomputed in backward of step 2; its release was requested in backward of step 2; holder unknown (not searched for after its last use); allocated by aten::gelu (9 times)
      Checked over 8 steps (21.5 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier. Where no holder is named and the last use was in backward: an output stored with its autograd graph (a loss, logits or log-probabilities appended to a list) can keep it. If no later backward needs the graph, store its detach() and drop other references to the graph, such as the loss. Where several storages of one kind were last used in backward and released later, not by autograd, something else kept them until then: the program's own hook, callback or a variable still referring to them, or a sharding library (FSDP, DeepSpeed ZeRO-3) whose reduce buffers, casts or gathered parameters stay allocated after their last use until a backward hook, a callback at the end of backward or its step frees them. MemSage does not see which. For a library's, check its settings that keep them (a separate reduce dtype, resharding, a limit on live parameters) and whether a newer release frees them after use. A retained autograd graph keeps its saved tensors the same way.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 8 steps (21.5 s).
      note: MemSage ran a garbage collection at every step boundary of the window (8 in all, 0.88 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Losses, gradients and parameter updates with no learning signal

────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

IMPACT
  GPU growth      none seen         8 steps watched

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      2,939.1 MiB       tracked peak 2,938.3 MiB at step 1 in backward; by category below, from step 1's
                                    startup peak; the peak is the highest bytes at an analysed point on this device;
                                    devices are never summed
    AUTOGRAD      1,504.0 MiB       51% of the tracked peak
    ACTIVATION    1,353.9 MiB       46% of the tracked peak
    INTERMEDIATE  80.0 MiB          3% of the tracked peak
    call site     1,536.0 MiB       NoGatherHandle.__init__:74 <- _no_gather_coalesced:913 <-
                                    Init._convert_to_deepspeed_param.<loca; AUTOGRAD 1,472.0 MiB + ACTIVATION 64.0 MiB;
                                    52% of the tracked peak; from step 1's startup peak
    call site     953.7 MiB         DeepSpeedZeroOptimizer_Stage3._setup_for_real_optimizer:782 <-
                                    DeepSpeedZeroOptimizer_Stage3.__i; ACTIVATION; 32% of the tracked peak
    call site     160.0 MiB         LinearFunctionForZeroStage3.forward:92 <- zero3_linear_wrap:149 <-
                                    build_model.<locals>.MLP.forw; ACTIVATION; 5% of the tracked peak
    call site     128.0 MiB         build_model.<locals>.MLP.forward:104 <- build_model.<locals>.Block.inner:115 <-
                                    LinearFunctionFo; ACTIVATION; 4% of the tracked peak
    call site     112.0 MiB         LinearFunctionForZeroStage3.backward:126; INTERMEDIATE 80.0 MiB + AUTOGRAD 32.0 MiB;
                                    4% of the tracked peak
    other sites   48.6 MiB          2% of the tracked peak
  cuda:0 outside the step
                  1,546.2 MiB       tracked requested bytes, not in the step peaks; setup 1,546.2 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 2,938.3 MiB, is not setup's)
  optimizer       AdamW foreach (inferred)
                                    configuration, not what executed

EVIDENCE  observed
  allocation site step 1 · runtime/zero/linear.py:126 in backward, allocated by aten::mm
                  32.0 MiB (partial: partial from arming)
                                    1 × 32.0 MiB; allocated since the recording started before the first optimizer step,
                                    still live at the step-1 optimizer post-hook, process-wide; partial from arming
  11 more recorded entries with --verbose

NEXT
  → HTML report
    memsage report <capture> --html report.html
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>
```

Key lines:

- `Model bound automatically: Net and AdamW (custom loop; found through DeepSpeed ZeRO-3 ...)`: `preflight` found the model through DeepSpeed's ZeRO-3 optimizer, without any change to the program.
- `[warn] GPU memory held across a peak after its last use`: `1,472.0 MiB in 46 storages (the largest 32.0 MiB), each last used by aten::matmul in backward of step 2; each released outside forward, backward and the optimizer step`. The report does not say what they are; by count and size they are consistent with the gathered frozen MLP weights (46 = 23 blocks x 2 weights, 32 MiB each), an inference.
- `64.0 MiB, last used by LinearFunctionForZeroStage3 in the forward recomputed in backward`: two such outputs, on the control too; not this bug, but a separate DeepSpeed hold (see the verdict).
- `GPU 0 peak 2,939.1 MiB`: the report's summary peak, tracked at step 1 in backward; the warning's step 2 peak is the same 2,939.1 MiB. Its largest site is the same `NoGatherHandle.__init__:74` as in `run`.

The control (PR #8482), run once the same way: no warning about storages like these. It shows the same
two recomputed `aten::gelu` outputs (128.0 MiB across its 1,835.1 MiB peak) and the same NCCL
communicator.

### How MemSage points to the problem

`preflight` warns about the symptom directly: 1,472 MiB in 46 storages of 32 MiB that stay allocated
across the backward peak after their last use and are freed only after backward. Its advice names a
sharding library's gathered parameters as one possible holder. `run`'s report shows that, at the backward peak, the largest single site is the ZeRO-3 parameter
gather (`NoGatherHandle.__init__`), about half of the peak. Gathered parameters should be released
after each module's backward, so a user sees that the release is not happening and is led to
DeepSpeed's release accounting for modules that run more than once under checkpointing, the
`ds_grads_remaining` counter that PR #8482 fixes.

# DeepSpeed: ZeRO-3 linear keeps the input of a frozen weight until backward

[← new-bugs](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | New bug found by MemSage (GPU peak memory) |
| Application | DeepSpeed 0.19.9 (ZeRO-3), PyTorch 2.14.1+cu130; also present in DeepSpeed 0.20.2 and master |
| Upstream report | [deepspeedai/DeepSpeed#9233](https://github.com/deepspeedai/DeepSpeed/issues/9233), open, filed by us after MemSage found it |
| Fix / control | [PR #9234](https://github.com/deepspeedai/DeepSpeed/pull/9234), open. The control is DeepSpeed 0.19.9 with that PR's `linear.py` change applied at run time |
| MemSage status | Reported |

### Summary

Under ZeRO-3, DeepSpeed replaces `torch.nn.functional.linear` with its own `LinearFunctionForZeroStage3`.
That function saves its input for backward even when the weight is frozen, although its backward then
never uses it. Every frozen linear layer keeps its input from forward until its backward. In the
reproduction the peak is 6,476.3 MiB against 4,620.3 MiB with the fix: 1,856.0 MiB more, all inside
backward, with identical losses.

### How MemSage found it

`memsage preflight --torch` on another ZeRO-3 case,
[deepspeed-zero3-ac-gathered-params-kept](../gpu-peak/deepspeed-zero3-ac-gathered-params-kept.md),
warned about two 64 MiB GELU outputs held across the step's peak after their last use by
`LinearFunctionForZeroStage3`. They appeared on that case's control too, so they were not its bug.
Following them to DeepSpeed's source gave this bug. No earlier report existed, so we reported it upstream
and proposed the fix.

### Root cause

`zero.Init` installs `LinearFunctionForZeroStage3` in place of `F.linear` (`memory_efficient_linear`, on
by default). Its `setup_context` calls `ctx.save_for_backward(input, weight, bias)` unconditionally. A
linear layer's input is needed only for the weight's gradient (`dW = dyᵀ · x`); the input's own gradient
needs the weight, not the input. Its `backward` follows that and reads the input only under
`ctx.needs_input_grad[1]`. With a frozen weight that branch never runs, so the saved input is dead
memory until the layer's backward. PyTorch's own linear does not save it in this case. The fix saves the
input only when the weight needs a gradient:

```python
ctx.save_for_backward(input if ctx.needs_input_grad[1] else None, weight, bias)
```

### Reproduction

- Model: 24 blocks of a trainable LayerNorm and an MLP (2048 -> 8192 -> 2048, no bias) with frozen
  weights, then a trainable head; 805,406,720 parameters in bf16, built under `zero.Init`. Torch AdamW
  over the trainable parameters. No activation checkpointing.
- ZeRO-3 with default settings, world size 1, 4,096 random bf16 tokens per step, 8 steps.
- In every block the frozen `up` keeps its LayerNorm output (16 MiB) and the frozen `down` keeps its
  GELU output (64 MiB).
- Bug: stock DeepSpeed 0.19.9. Control: the same with PR #9234's change applied.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB); DeepSpeed 0.19.9 built from its sdist
  without native ops, torch 2.14.1+cu130, Triton 3.8.0, CPython 3.12.

### Measured impact

Measured without MemSage, and identical under MemSage.

| | Bug (stock) | Control (PR #9234) |
|---|---|---|
| Peak allocated | 6,790,876,160 B (6,476.3 MiB) | 4,844,719,104 B (4,620.3 MiB) |
| Peak reserved | 6,496 MiB | 4,672 MiB |
| Allocated at start of steps 2-8 | 2,696,446,976 B | 2,696,446,976 B |
| Losses | identical in every step | |

Difference at the peak: 1,946,157,056 B (1,856.0 MiB). The upstream issue has a smaller repro on
DeepSpeed 0.20.2 and master (1,152 MiB held between forward and backward, 528 MiB with the fix), and the
fix PR measures a ZeRO-3 training step: peak 1,424 MiB, 784 MiB with the fix, same loss and step time.

### Limitations

- One synthetic model, bf16, world size 1, one host, one torch and one DeepSpeed version.
- The control is an unmerged fix applied at run time, not a released DeepSpeed.
- `preflight` was run on the bug only.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch --steps 8` binds the training loop automatically through
ZeRO-3 and warns that 1,536.0 MiB stayed allocated across the backward peak of step 2 after its last
use: 64.0 MiB storages allocated by `aten::gelu` at `scenario.py:105`, each last used by
`LinearFunctionForZeroStage3` in forward and released only in backward. 1,536.0 MiB is the 24 GELU
outputs (24 x 64 MiB) that the frozen `down` projections keep: this bug. The report does not name the
holder, and it does not name the 24 LayerNorm outputs (16 MiB each) that the frozen `up` projections
also keep. Its text lists one 64.0 MiB line "(16 times)" under the 1,536.0 MiB headline. `preflight` was
not run on the control.

`memsage run --torch`, bug and control, measured both peaks exactly, in backward. On the bug the GELU
outputs are a site of their own, `MLP.forward:105`, 1,536.0 MiB, and the LayerNorm outputs
`layer_norm:2993`, 384.8 MiB; the control has neither. It raises no finding.

### How it was run

`memsage preflight --torch --steps 8 --seconds 600`, one launch of the bug, 2026-12-05. `memsage run
--torch`, one launch of the bug and one of the control, the same day.

| | |
|---|---|
| Python | CPython 3.12.8 |
| PyTorch | 2.14.1+cu130 |
| Libraries | DeepSpeed 0.19.9, Triton 3.8.0, NCCL 2.30.7 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.112.07 |

### memsage preflight report

`memsage preflight --torch --steps 8`, bug program; the text is `memsage report --color never <capture>`
on that capture, its preflight section.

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
      Checked over 8 steps (11.3 s).
      Not checked: GPU memory outside the PyTorch allocator — some step boundaries had no complete, validated ledger snapshot, so the judged steps have gaps.
      Not checked: GPU memory outside the PyTorch allocator — a PyTorch allocator segment matched no driver allocation the ledger saw.
      -> Use an NCCL release with NVIDIA/nccl 75cf8f6f (one-rank communicators made cheap), or avoid NCCL for one-rank groups: skip their collectives, or create them with backend='gloo'. With NCCL_CUMEM_ENABLE=0 (or wherever cuMem is unavailable) NCCL also allocates its 512 MiB NET proxy pool for them.
  [warn] GPU memory held across a peak after its last use
      1,536.0 MiB of GPU memory stayed allocated across the peak of step 2 (6,476.0 MiB) after its last observed use:
  64.0 MiB, last used by LinearFunctionForZeroStage3 in the forward of step 2; its release was requested in backward of step 2; holder unknown (not searched for after its last use); allocated at scenario.py:105 in forward (aten::gelu) (16 times)
      Checked over 8 steps (11.3 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 8 steps (11.3 s).
      note: MemSage ran a garbage collection at every step boundary of the window (8 in all, 0.81 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Losses, gradients and parameter updates with no learning signal
```

Key lines:

- `Model bound automatically: Net and AdamW (custom loop; found through DeepSpeed ZeRO-3 ...)`:
  `preflight` found the model through DeepSpeed's ZeRO-3 optimizer, without any change to the program.
- `[warn] GPU memory held across a peak after its last use`: `1,536.0 MiB ... across the peak of step 2
  (6,476.0 MiB)`, storages allocated by `aten::gelu` at `scenario.py:105`, `last used by
  LinearFunctionForZeroStage3 in the forward`, released `in backward`.
- `[warn] GPU memory outside the PyTorch allocator`: the one-rank NCCL communicator DeepSpeed creates at
  world size 1, 388.0 MiB; not this bug.

### How MemSage points to the problem

The warning says that the GELU outputs are last used by DeepSpeed's `LinearFunctionForZeroStage3` in
forward, yet stay allocated until backward, across the step's peak. A GELU output is needed in backward
only if something saved it, and GELU saves its input, not its output. So the holder is the linear
function that consumed it. Its `setup_context` saves the input unconditionally, and its `backward` uses
the input only for the weight's gradient, which a frozen weight does not have. That is the bug, and the
one-line fix in PR #9234.

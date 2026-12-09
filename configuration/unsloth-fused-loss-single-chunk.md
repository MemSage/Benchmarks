# Unsloth: fused cross-entropy loss collapses to one chunk on long rows, full logits built

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a default memory optimization silently not applied) |
| Application | unsloth 2026.3.8 with unsloth_zoo 2026.3.4, transformers 5.3.0, PEFT 0.21.2, TRL 0.24.0, torch 2.11.0+cu130 |
| Upstream report | [unslothai/unsloth#4504](https://github.com/unslothai/unsloth/issues/4504) (closed 2026-10-09): QLoRA on Qwen3.5-2B, batch 2, 4096 context, `CUDA out of memory. Tried to allocate 7.58 GiB` |
| Fix / control | [unsloth-zoo PR #857](https://github.com/unslothai/unsloth-zoo/pull/857) caps the chunk target at 4 GB and rounds the chunk count up; [PR #947](https://github.com/unslothai/unsloth-zoo/pull/947) budgets 16 bytes per logit. The control is the maintainer's fixed pair, unsloth 2026.10.3 / unsloth_zoo 2026.10.3 |
| MemSage status | Reported (the fixed control was not run on the build that reported it) |

### Summary

Unsloth computes the training loss with a fused cross-entropy that splits the `tokens × vocabulary`
logits into chunks, so that they never exist at once. The user asks for nothing here: the chunking
is a framework default. With unsloth_zoo 2026.3.4, long rows get one chunk, so the full logits are
built in one piece. Nothing warns; on a card with room the step completes. The report's 12 GB card ran out of memory
allocating 7.58 GiB, which is 2 × 4096 × 248,320 × 4 B: the full fp32 logits.

### Root cause

`unsloth_zoo/fused_losses/cross_entropy_loss.py`, `_get_chunk_multiplier` and `get_chunk_size`
(2026.3.4, condensed):

```python
target_gb = free_gb * 0.5                                         # half of the free GPU memory
multiplier = (vocab_size * 4 / 1024 / 1024 / 1024) / (target_gb)  # 4 bytes per logit
n_splits = (bsz*qlen) * multiplier / 4
n_splits = max(round(n_splits) * 4, 1)
```

`round` gives 0 whenever the full fp32 logits are at most the free GPU memory, so the result is one
chunk exactly when the logits "fit" by this count. The count is too low: the maintainer puts the real
transient at about 4 times the 4 bytes per logit.

### Reproduction

- A randomly initialized Qwen2 (hidden size 64, 2 layers, 31.9 M parameters, bf16) with the
  vocabulary of Qwen3.5 (248,320); it runs through Unsloth's Llama-family patched forward. The loss
  memory depends on tokens × vocabulary, not on the model body.
- LoRA, batch 2 × 4096 random tokens, a plain loop of 3 AdamW steps.
- Control: unsloth 2026.10.3 / unsloth_zoo 2026.10.3, everything else the same.
- Environment: NVIDIA RTX PRO 4500 Blackwell (32 GB, about 31 GiB free), CPython 3.12.15,
  torch 2.11.0+cu130.

### Measured impact

Without MemSage, 3 runs per arm:

| Arm | Chunks per step | Step peak allocated (steps 2 and 3) | Step excess over the full fp32 logits (8,136,949,760 B) |
|---|---|---|---|
| bug: unsloth 2026.3.8 / unsloth_zoo 2026.3.4 | **1** | **8,228,404,736 B** | **1.0007 to 1.0008 ×** |
| fixed: unsloth 2026.10.3 / unsloth_zoo 2026.10.3 | 8 | 1,110,613,504 B | 0.1257 to 0.1258 × |

The step excess is what a step allocates above the memory held before it; the three runs of an arm
agree to the byte. The bug's step peak is 7.4 times the control's. On the 32 GB card the step completes;
on the report's 12 GB card it ran out of memory.

### Limitations

- A tiny model with random weights, one GPU and one free-memory state. The buggy chunk count depends
  on the free GPU memory at the call; with less than about 7.6 GiB free, the buggy version would
  split this shape. That was not run.
- The real Qwen3.5-2B 4-bit run, its out-of-memory error and `SFTTrainer` were not run.
- Only the maintainer's two version pairs; versions between the two fixes were not run.

## Part 2: MemSage report

### Verdict

**Reported.** Under `memsage preflight --torch`, the full-temporaries check (B22, "Full logits or
attention scores at the peak") warns that the full 16-bit logits were alive at the peak of each
judged step while Unsloth's fused-loss forward was in use, so a smaller temporary was expected. The
fixed control was not run on this build, so false alarms on it were not checked. Earlier MemSage
builds did not report this case: no check looked for the full logits, and the requested-optimization
check (B13) has no hook in Unsloth's loss.

### How it was run

`memsage preflight --torch --no-auto-bind --steps 4 --seconds 480` on the workload, which binds the
model and optimizer itself; no contract. One launch of the bug, 2026-12-07, with the command and
environment of the case's own harness. The harness's frozen criteria, applied to the launch's output,
score the bug launch as detected; a detection of the case by those criteria also needs MemSage to
stay silent on the fixed arm, which was not run.

| | |
|---|---|
| MemSage | built from memsage-core `main` at `f8b574dff` (2026-12-07), which includes PR #1381, GPU analysis built in |
| Python | CPython 3.12.15 |
| PyTorch | 2.11.0+cu130 |
| Libraries | unsloth 2026.3.8, unsloth_zoo 2026.3.4, transformers 5.3.0, PEFT 0.21.2, TRL 0.24.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### memsage run report

Not run for this case on this build.

### memsage preflight report

Bug (unsloth_zoo 2026.3.4), the end of the launch's output, with the output directory written as
`<output>`:

```text
preflight: WARN
  [warn] GPU memory held across a peak after its last use
      3,880.0 MiB of GPU memory stayed allocated across the peak of step 2 (7,847.8 MiB) after its last observed use:
  3,880.0 MiB, last used by aten::mm in the forward of step 2; its release was requested in the forward of step 2; holder unknown (not searched for after its last use) (2 times)
      Checked over 3 steps (3 microsteps, 45.5 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier.
  [warn] Full logits or attention scores at the peak
      The full logits were alive at the peak of step 2 on cuda:0 (7,847.8 MiB), where a smaller temporary was expected:
  3,880.0 MiB full logits (16-bit, 49% of the peak) made by `UnslothFusedLoss`, in forward of step 2
  3,880.0 MiB full logits (16-bit, 49% of the peak) made by `UnslothFusedLoss`, in forward of step 2
Expected smaller because Unsloth's fused cross-entropy loss runs (`unsloth.models.llama.CausalLM_fast_forward.<locals>._CausalLM_fast_forward` on `base_model.model`).
In 2 judged step peaks in all.
      -> A chunked or fused loss computes the loss in pieces, so the full logits never exist at once: check why it took the full path (its chunk count, an evaluation or configuration path, a fallback). A fused attention kernel (SDPA's flash or memory-efficient kernel, FlashAttention, a compiled FlexAttention) never materializes the scores: check why it fell back (an attention mask or dtype it does not take, `output_attentions`, an uncompiled `flex_attention`). If the full temporary is intended, declare it in the contract's B22 section. A lower point can move the peak to another moment, so the saving is an upper bound.
  [pass] Requested optimizations that did not run
      No flex_attention call ran the unfused implementation. Attention ran a fused backend: aten::_scaled_dot_product_flash_attention (6 calls).
      Checked over 3 steps (3 microsteps, 45.5 s).
      Not checked: requested optimizations — compiled code ran, and what its kernels do is not observed.
      Not checked: requested optimizations — a backward built a graph of itself, so its operators cannot be told from a recomputation.
      Not checked: requested optimizations — the operator observer failed or reached a limit, so an operator it did not see may have run.
      note: torch 2.11.0+cu130 was observed, but the check was tested with torch 2.14.
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 3 (rank 0): libcublas.so.13 16.3 MiB.
      Where it was allocated:
        libcublas.so.13 8.1 MiB in 3 allocations (no symbols)
        libcublas.so.13 8.1 MiB in 3 allocations (no symbols) [from lora/layer.py:1088 in Linear.forward]
      Checked over 3 steps (3 microsteps, 45.5 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 3 steps (3 microsteps, 45.5 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (3 in all, 0.69 s per process); those steps ran with this memory freed
preflight advisory reports: <output>
```

Key lines:

- `The full logits were alive at the peak of step 2 on cuda:0 (7,847.8 MiB), where a smaller
  temporary was expected`: B22 matched storages alive at the step's peak against the size of the full
  logits for the batch the model was called with. Each of the two lines is a storage of
  4,068,474,880 B, exactly 2 × 4096 × 248,320 × 2 B: the full logits in 16-bit, 49% of the peak
  each. The two storages read the same, so the line appears twice.
- `Expected smaller because Unsloth's fused cross-entropy loss runs`: the module that owns the
  output embedding runs Unsloth's patched forward, whose loss should never build the full logits.
- `In 2 judged step peaks in all`: steps 2 and 3 (the first step is not judged).
- `[warn] GPU memory held across a peak after its last use` on the same 3,880 MiB is a known false
  positive here: the compiled loss's Triton kernels read the logits during the peak, and MemSage
  does not see those uses.

### How MemSage points to the problem

MemSage names the temporary that the fused loss exists to prevent, its size, and that Unsloth's fused
loss was in use. Its advice, "check why it took the full path (its chunk count, …)", leads to
`get_chunk_size`, which returns 1 for this shape, and the fix is the newer chunk count.

# Accelerate: FSDP2 upcasts the frozen LoRA base weights to fp32

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | Hugging Face Accelerate `0cca1ddb` (1.13.0.dev0; its `fsdp_utils.py` is identical to 1.12.0's), torch 2.11.0+cu130 |
| Upstream report | [huggingface/accelerate#3844](https://github.com/huggingface/accelerate/issues/3844) "FSDP2 with lora take more memory than FSDP" (2025-11-21) |
| Fix / control | [huggingface/accelerate#3848](https://github.com/huggingface/accelerate/pull/3848) "Upcast FSDP2 parameters only if requires_grad" (merged as `d1c96ba9`); the control is that commit |
| MemSage status | Reported |

### Summary

A user loads a LoRA base model in bf16 and trains it with FSDP2 and bf16 mixed precision through
Accelerate. `accelerator.prepare` silently converts the frozen base to fp32: a 1 GiB bf16 base is
stored as 2 GiB, and allocated CUDA memory is exactly 1,073,741,824 B higher than with the fix, from
`prepare` to the last step. Nothing fails, and the losses are the same, since FSDP2 still computes in
bf16. Asked for: a bf16 base. Got: an fp32 base.

### Root cause

After `fully_shard`, `fsdp2_prepare_model` runs:

```python
model_dtype = getattr(model, "dtype", None)
if accelerator.mixed_precision != "no" and (model_dtype is None or model_dtype != torch.float32):
    model = model.to(torch.float32)          # every floating parameter, frozen ones included
```

A plain `nn.Module` (as a PEFT model is here) has no `dtype`, so under bf16 mixed precision every
floating parameter is converted, including the frozen base. PR #3848 upcasts only parameters that
require grad and are not already fp32.

### Reproduction

- A synthetic model of 16 blocks × 2 LoRA linears: 32 frozen `Linear(4096, 4096)` base weights in
  bf16 (1 GiB) and fp32 LoRA adapters of rank 16 (16 MiB, PEFT's default adapter dtype);
  `Accelerator(mixed_precision="bf16")` with FSDP2, `prepare`, 20 AdamW steps on random inputs.
- Control: the fix commit `d1c96ba9`. Two further controls (mixed precision off; an fp32 base) are
  identical between the commits.
- One GPU, world size 1. Environment: NVIDIA RTX PRO 4500 Blackwell, CPython 3.12.15, torch 2.11.0+cu130.

### Measured impact

Without MemSage, 3 repetitions, every value identical in all 3:

| Arm | Frozen base dtype / bytes | Allocated after `prepare` | Allocated, steps 1–20 | Peak in `prepare` | Peak in training |
|---|---|---|---|---|---|
| bug | **fp32 / 2,147,483,648** | **2,164,260,864** | 2,219,048,960 (flat) | 4,328,554,496 | 3,469,346,304 |
| fixed | bf16 / 1,073,741,824 | 1,090,519,040 | 1,145,307,136 (flat) | 2,181,070,848 | 2,375,009,792 |

The difference is exactly 1,073,741,824 B after `prepare` and at step 20: static, not a leak. Losses
are identical (3.019 → 1.192).

### Limitations

- One GPU at world size 1 and a synthetic model; no multi-rank FSDP2 and no PEFT/transformers model.
- With bf16 trainable parameters the fixed commit crashes in `optimizer.step()`
  ([accelerate#3905](https://github.com/huggingface/accelerate/pull/3905)); the adapters are fp32 here,
  as PEFT makes them by default.

## Part 2: MemSage report

### Verdict

**Reported.** Under `memsage preflight --torch`, with a contract that declares the base's load dtype
(`"base_dtype": "bfloat16"`), the LoRA check (E8, "LoRA setup and trainability") warns on the bug
that the frozen base Linear weights are 2.0 GiB of float32 on `cuda:0` where bfloat16 was declared.
On the fixed control, run on the same MemSage build, E8 has no finding but gives no verdict either: its
status is `skip` and its coverage `inconclusive`, from the same coverage gaps as on the bug. Its census
of the base found 1,090,519,040 B (the 1 GiB bf16 base plus the fp32 adapters, which it counts as
base). A control whose check gives no verdict does not show that MemSage tells the fix from the bug, so
the case counts as Reported, not Detected. The control's report has two findings about other issues: a warning
about FSDP2's unshard copies at world size 1 (PyTorch #201858, below), which only the control gets:
the check flags same-dtype unshard copies, and only the control's bf16 base gives one (the bug's
unshard copy is a cast from fp32), and the same 37.1 KiB potential leak in
PyTorch's `_op_schema.py` as the bug's report.

### How it was run

`torchrun --standalone --nproc_per_node=1` running `memsage preflight --torch --contract intent.json`
on the workload, condition C1 (bf16 base, bf16 mixed precision); the contract is the case's E8 intent
(LoRA adapters only, base not quantized) with `"base_dtype": "bfloat16"`. One launch per arm,
2026-12-06, on one MemSage build; `preflight` stopped each run after its 5-step window.

| | |
|---|---|
| MemSage | 2026-12-06 build of memsage-core `main` |
| Python | CPython 3.12.15 |
| PyTorch | 2.11.0+cu130 |
| Libraries | Accelerate `0cca1ddb` (bug) / `d1c96ba9` (fixed) |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### memsage run report

Not run for this case on this build.

### memsage preflight report

Bug (`0cca1ddb`), the end of the launch's output, with the output directory written as `<output>`:

```text
preflight: WARN
  Model bound automatically: FSDPModel and AdamW (custom loop).
  [warn] LoRA setup and trainability
      LoRA target findings were observed; base weights not quantized (plain fp32, 2.0 GiB).
        frozen base Linear weights: expected bfloat16 storage (declared base_dtype), found 2.0 GiB float32 on cuda:0. Check whether a wrapper or a mixed-precision setting converted the frozen weights after loading; declare base_dtype if the wider storage is intended.
      Checked over 5 steps (6.7 s).
      Not checked: LoRA setup — reading the LoRA layout failed.
      Not checked: LoRA setup — no LoRA path could be observed.
      Not checked: LoRA setup — a required training event was not reported.
  Potential leak at distributed/tensor/_op_schema.py:484 (__post_init__): grew 37.1 KiB over 7.306 s (pid 1783747)
  Delayed free at fsdp_utils.py:712 (fsdp2_prepare_model): `original_sd` holds 1.0 GiB in 95 Tensors on cuda:0, 25% of
  the 4.0 GiB peak of tracked CUDA bytes on cuda:0; fsdp2_prepare_model does not read it again but keeps it until
  fsdp2_prepare_model returns (pid 1783747)
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 5 (rank 0): libcublas.so.13 16.3 MiB; not growing.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (6.8 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (6.8 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.39 s per process); those steps ran with this memory freed
  [skip] 2 checks not decided (why: --json): Requested optimizations that did not run; Losses, gradients and parameter updates with no learning signal
preflight advisory reports: <output>
```

Fixed (`d1c96ba9`):

```text
preflight: WARN
  Model bound automatically: FSDPModel and AdamW (custom loop).
  [warn] FSDP2 parameters held twice by an unshard copy
      1,024.0 MiB of FSDP2 parameters held twice at the end of `the model`'s forward (every group unsharded at that moment, not only that module's): 32 parameters whose shard is already the whole parameter (a shard group of size 1), copied by FSDP's unshard into a new buffer with the same dtype and device (`blocks.0.l1.base.weight`, 32.0 MiB; `blocks.0.l2.base.weight`, 32.0 MiB; `blocks.1.l1.base.weight`, 32.0 MiB; …). A group that FSDP reshards after forward is copied again for its backward.
      -> FSDP2 copies a shard at every unshard even when the shard is the whole parameter (PyTorch issue #201858). With one rank, run the model unwrapped, or with `DistributedDataParallel` in place of `replicate()`. Under `fully_shard`, a shard group of size 1 does not shard: shard over more ranks, or drop the wrapper on that dimension.
  Potential leak at distributed/tensor/_op_schema.py:484 (__post_init__): grew 37.1 KiB over 6.794 s (pid 1806846)
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 5 (rank 0): libcublas.so.13 16.3 MiB; not growing.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (6.5 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (6.5 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.42 s per process); those steps ran with this memory freed
  [skip] 2 checks not decided (why: --json): Requested optimizations that did not run; Losses, gradients and parameter updates with no learning signal
preflight advisory reports: <output>
```

Key lines:

- Bug: `frozen base Linear weights: expected bfloat16 storage (declared base_dtype), found 2.0 GiB
  float32 on cuda:0`: E8's finding `LORA_BASE_DTYPE_WIDER_THAN_REQUESTED`, on exactly the 32 frozen
  base weights (2,147,483,648 B); the fp32 adapters are trainable and not compared.
- Fixed: no E8 line. In `--json` its census measured 1,090,519,040 B of base (the 1 GiB bf16 base plus
  the fp32 adapters, which it counts as base) and made no finding.
- Both: `Not checked: LoRA setup — ...`: E8 could not read this synthetic model's LoRA layout, so its
  coverage is incomplete on both arms (`partial` on the bug, `inconclusive` on the control); the
  base-precision comparison ran on both.
- Fixed: `[warn] FSDP2 parameters held twice by an unshard copy` is not this bug. At world size 1
  FSDP2 copies every shard at each unshard, although the shard is the whole parameter (PyTorch issue
  #201858). The check counts copies of the same dtype: the fixed arm's bf16 base is copied into bf16,
  while the bug arm's fp32 base is cast to bf16, which it does not count.
- Bug: `Delayed free at fsdp_utils.py:712`: Accelerate keeps `original_sd`, a 1 GiB copy of the state
  dict, until `fsdp2_prepare_model` returns; a separate, known issue
  ([accelerate#4511](https://github.com/huggingface/accelerate/issues/4511)).

### How MemSage points to the problem

The user declared that the base was loaded in bf16, and MemSage reports that the frozen base sits on
the GPU as 2.0 GiB of float32. Its advice, "Check whether a wrapper or a mixed-precision setting
converted the frozen weights after loading", leads to the one wrapper that runs between loading and
training with mixed precision on: `accelerator.prepare`, whose `fsdp2_prepare_model` calls
`model.to(torch.float32)` on the whole model.

# PEFT: the MetaMathQA benchmark's `run.py` keeps the logits alive through `backward()`

[← new-bugs](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | New bug found by MemSage (GPU peak memory: a dead reference) |
| Application | PEFT `method_comparison/MetaMathQA/run.py`, on `main` (`26d926a`) and in v0.18.0; run here with torch 2.14.1+cu130, transformers 4.57.6, peft 0.21.0 |
| Upstream report | [huggingface/peft#4300](https://github.com/huggingface/peft/issues/4300), open, filed by us after MemSage found it. A maintainer reproduced it on 2026-12-07, called it "a nice small optimization", and asked whether the image-gen benchmark has the same pattern; the issue is not yet approved for a PR. [Our comment](https://github.com/huggingface/peft/issues/4300#issuecomment-7470352983) gives the one-line fix, PR #4301, and its measured saving |
| Fix / control | [PR #4301](https://github.com/huggingface/peft/pull/4301), `del outputs` after `loss = outputs.loss`. PEFT's PR triage bot closed it unmerged on 2026-12-07 because the issue was not yet approved; it can be reopened once it is. The control is the reproduction with that change |
| MemSage status | Detected |

### Summary

PEFT's method-comparison benchmark takes the loss from the model output and keeps the output in a
local, `outputs`, until the next step rebinds it. Nothing reads `outputs` after the loss is taken, but
`outputs.logits` (batch x sequence x vocabulary, bf16) stays allocated through `backward()`, where the
step peaks. The loss works on its own float32 copy, so autograd does not keep the bf16 logits, and
`del outputs` frees them before backward. In the reproduction the step's peak allocated is
6,745.8 MiB against 6,217.2 MiB with `del outputs`, exactly the 528.6 MiB of logits, with the same
losses up to CUDA nondeterminism. Every method in the benchmark pays the same cost, so the comparison
itself is not affected; the cost is memory at every step's peak.

### How MemSage found it

`memsage preflight --torch` on another case,
[peft-metamath-empty-cache-gc-every-step](../performance/peft-metamath-empty-cache-gc-every-step.md),
on PEFT v0.18.0's `run.py`, did not name that case's bug (`empty_cache()` and `gc.collect()` every
step) but warned that up to 527.4 MiB of bf16 logits stayed allocated across the step's peak after
their last use, and for one step named the holder, `outputs['logits']` in `run.py`. Without MemSage,
`del outputs` right after the loss lowered that run's peak allocated from 6,881.1 to 6,331.8 MiB with
the same loss. PEFT's `main` still has the code, and no earlier report existed, so we reported it
upstream and proposed the fix.

### Root cause

`train()` in `method_comparison/MetaMathQA/run.py` (`main`, lines 282-284):

```python
            with autocast_ctx():
                outputs = model(**batch, num_items_in_batch=num_items_in_batch)
                loss = outputs.loss
            grad_scaler.scale(loss).backward()
```

`outputs` is read once, for `outputs.loss`, and rebound only by the next step's forward, after the
optimizer step. The model's loss upcasts the logits to float32 before the cross entropy (in
transformers' `ForCausalLMLoss`), so the graph saves the float32 copy, not the bf16 logits: the only
reference to them is `outputs`. Backward allocates on top of them, and the step peaks there. The fix
deletes the name:

```diff
             with autocast_ctx():
                 outputs = model(**batch, num_items_in_batch=num_items_in_batch)
                 loss = outputs.loss
+                # nothing reads the outputs (logits) after this; free them before backward
+                del outputs
             grad_scaler.scale(loss).backward()
```

### Reproduction

- Workload: the issue's script, `run.py`'s training step (`model(**batch, num_items_in_batch=...)`,
  `loss = outputs.loss`, backward, `clip_grad_norm_`, AdamW) with Qwen2.5-0.5B loaded in bf16 without
  autocast (`run.py`'s default `use_amp: false`, where the `GradScaler` is disabled and `scale(loss)`
  returns `loss`), LoRA r = 32 / alpha 64 (the `*-rank32` experiments), batch 4 x 456 random token IDs,
  20 steps. The measure is `torch.cuda.max_memory_allocated()` over steps 5-20.
- Bug: the step as `run.py` does it. Control: `del outputs` right after the loss is taken, the change
  of PR #4301.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.112.07, torch 2.14.1+cu130,
  transformers 4.57.6, peft 0.21.0, CPython 3.12.8.

### Measured impact

Measured without MemSage, one launch each, steps 5-20.

| | Bug (`outputs` kept) | Control (`del outputs`) |
|---|---|---|
| Peak allocated | 7,073,457,152 B (6,745.8 MiB) | 6,519,194,624 B (6,217.2 MiB) |
| Peak reserved | 8,012.0 MiB | 7,990.0 MiB |
| Loss at step 20 | 12.3602 | 12.3596 |

Difference: 554,262,528 B (528.6 MiB), exactly the bf16 logits (4 x 456 x 151,936 x 2 B), 7.8% of the
bug's peak. The losses differ by at most 0.0016 over the 20 steps (CUDA nondeterminism). The issue
measured the same saving on torch 2.9.1 (6,699.5 vs 6,171.0 MiB allocated), where peak reserved also
fell, by 1,080 MiB; here it fell by only 22 MiB. For the benchmark's default model,
`meta-llama/Llama-3.2-3B` (vocabulary 128,256), at batch 4 x up to 768 tokens, the logits are up to
about 750 MiB; that was not measured.

### Limitations

- One model (Qwen2.5-0.5B, not the default Llama-3.2-3B), random token IDs, one shape, one GPU, one
  launch per arm and stage.
- The workload is `run.py`'s step, not `run.py`. `run.py` reports `accelerator_memory_max` from
  `max_memory_reserved()` over the whole run, evaluation included; how much that figure changes was not
  measured, and the maintainer saw a smaller change there than in the training logs.
- `preflight` checks a 5-step window and stops the workload.

## Part 2: MemSage report

### Verdict

**Detected.** On the bug, `memsage preflight --torch` warns twice about the same 528.6 MiB: the dead
references check (B14) names `outputs.logits`, held only by a local the code does not read again,
through backward of step 2, the step's peak (6,735.0 MiB), not saved for backward; and the
held-across-peak check says that 528.6 MiB, last used by `aten::to` (the loss's float32 upcast), stayed
allocated across that peak, "held only by outputs.logits". Its remedy, "taking the loss inside a helper
so the model's outputs die with it", or `del` after the last use, is PR #4301. On the control, run the
same way on the same build, neither check warns and `outputs` is not named; the tracked peak is
6,206.4 MiB, 528.6 MiB lower. Both reports also have a delayed free of `source` (1.0 GiB) in
transformers' `fixed_cross_entropy`, the same in both arms and not this bug.

### How it was run

`memsage preflight --torch -o CAPTURE workload.py --variant {bug,release} --pace 0.5 --output X.json`,
one launch per arm, 2026-12-07, with MemSage built from memsage-core main `205f66e37`; then `memsage
report` on each capture. The model and optimizer were bound automatically. The control's launch used
the same build, environment and arguments, after the bug's.

| | |
|---|---|
| Python | CPython 3.12.8 |
| PyTorch | 2.14.1+cu130 |
| Libraries | transformers 4.57.6, peft 0.21.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.112.07 |

### memsage preflight report

Bug, `memsage report <capture>`, its preflight section (the summary and per-process sections that
follow are cut):

```text
preflight: WARN
  Model bound automatically: PeftModelForCausalLM and AdamW (custom loop).
  [warn] GPU memory held only by dead Python references
      528.6 MiB is held only by locals the code does not read again, held through backward of step 2 (this call's peak 6,735.0 MiB, the step's peak):
  outputs.logits (528.6 MiB)  workload.py:59 in main, held until the function returns
    last read or written by to in forward of step 2
  input_ids (0.0 MiB)  workload.py:59 in main, held until the function returns
    last read or written by embedding in forward of step 2
  batch[attention_mask] (0.0 MiB)  workload.py:59 in main, held until the function returns
    last read or written by to in forward of step 2
  batch[labels] (0.0 MiB)  workload.py:59 in main, held until the function returns
    last read or written by pad in forward of step 2
  528.6 MiB of it idle across the step's peak; not saved for backward
      Checked over 5 steps (15.2 s).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [warn] GPU memory held across a peak after its last use
      528.6 MiB of GPU memory stayed allocated across the peak of step 2 (6,735.0 MiB) after its last observed use:
  528.6 MiB, last used by aten::to in the forward of step 2; its release was requested outside forward, backward and the optimizer step of step 3; held only by outputs.logits, workload.py:59 in main (dead references, B14); not saved for backward; allocated at modeling_qwen2.py:463 in forward (aten::mm) (3 times)
      Checked over 5 steps (15.2 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier.
  Delayed free at loss_utils.py:41 (fixed_cross_entropy): `source` holds 1.0 GiB in 1 Tensor on cuda:0, 16% of the 6.6
  GiB peak of tracked CUDA bytes on cuda:0; fixed_cross_entropy does not read it after line 36 but keeps it until
  fixed_cross_entropy returns (pid 2207006)
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 5 (rank 0): libcublas.so.13 16.3 MiB; not growing.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (15.2 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (15.2 s).
```

Control, the same command with `--variant release`; its report starts with the delayed free, since it
has no warning:

```text
DELAYED FREE
  Delayed free at loss_utils.py:41 (fixed_cross_entropy): `source` holds 1.0 GiB in 1 Tensor on cuda:0, 17% of the 6.1
  GiB peak of tracked CUDA bytes on cuda:0; fixed_cross_entropy does not read it after line 36 but keeps it until
  fixed_cross_entropy returns (pid 2208702)
  Model bound automatically: PeftModelForCausalLM and AdamW (custom loop).
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 5 (rank 0): libcublas.so.13 16.3 MiB; not growing.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (14.2 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (14.2 s).
```

In `memsage report --json` the dead references and held-across-peak checks are `warn` on the bug and
`pass` on the control. The tracked GPU peak, at step 2 in backward, is 6,735.0 MiB on the bug and
6,206.4 MiB on the control.

Key lines:

- `outputs.logits (528.6 MiB)  workload.py:59 in main, held until the function returns`: the name,
  the size, and the line the hold is seen at, `loss.backward()`.
- `held through backward of step 2 (this call's peak 6,735.0 MiB, the step's peak)` and `not saved for
  backward`: the logits are at the peak, and autograd does not need them.
- `last used by aten::to in the forward of step 2`, `held only by outputs.logits`, `allocated at
  modeling_qwen2.py:463 in forward (aten::mm)`: their last use is the loss's float32 upcast, and
  nothing else holds them; line 463 is the `lm_head` projection.
- `Delayed free at loss_utils.py:41 (fixed_cross_entropy): source`: in both arms; `source` is the
  float32 copy of the logits, which its caller `ForCausalLMLoss` also keeps until
  `fixed_cross_entropy` returns, so deleting `source` alone would free nothing (read in transformers
  4.57.6, not measured). Not this bug.

### How MemSage points to the problem

The warnings name the local, `outputs`, and its field, `logits`, with their size and the line where
they are still held, the backward call. They add that the logits were last used in forward by the
float32 upcast and are not saved for backward, so nothing but the local keeps them through the
step's peak. That points to the three lines of `run.py`'s step, where `outputs` lives on after
`loss = outputs.loss`, and the remedy MemSage prints, `del` the name after its last use, is the
one-line fix of PR #4301.

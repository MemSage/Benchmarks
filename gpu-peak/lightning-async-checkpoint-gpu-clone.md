# Lightning: `AsyncCheckpointIO` snapshots checkpoints on the GPU

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch Lightning `62e49e02` (`2.6.0-255-g62e49e021`, `AsyncCheckpointIO`), PyTorch 2.9.1+cu128 |
| Upstream report | [Lightning-AI/pytorch-lightning#21630](https://github.com/Lightning-AI/pytorch-lightning/issues/21630), closed by the fix |
| Fix / control | [PR #22092](https://github.com/Lightning-AI/pytorch-lightning/pull/22092), "Stage AsyncCheckpointIO tensor snapshots on CPU", merged 2026-11-27 as `4882f6bd`; the bug arm is its parent |
| MemSage status | Reported |

### Summary

`AsyncCheckpointIO` writes checkpoints on a background thread and first takes a point-in-time
snapshot of every tensor with `t.detach().clone()`. For CUDA tensors the snapshot is made on the GPU
and stays there until the writer has saved it, so when saves come faster than the writer finishes
them, each pending checkpoint keeps a full GPU copy of the weights and optimizer state. In the
reproduction the peak is 14,354.3 MiB against 2,578.3 MiB with the fix's CPU snapshot (7 saves
queued). The copy itself is needed; its device is wrong.

### Root cause

`_clone_tensor` in `lightning/pytorch/plugins/io/async_plugin.py` is:

```python
t.detach().clone()
```

which copies on the tensor's own device. `save_checkpoint` applies it to the whole checkpoint, then
queues the write on a one-thread `ThreadPoolExecutor`; the queued call holds the copies until it runs.
The fix is `t.detach().to(device="meta" if t.is_meta else "cpu", copy=True)`: pending snapshots live
in host memory. The reporter's 15 GB checkpoint raised allocated GPU memory from 21.54 GB to 37.54 GB
at the clone; with the CPU snapshot it stayed at 21.54 GB.

### Reproduction

- A Lightning `Trainer` on one GPU: two bias-free `Linear(8192, 8192)` fp32 (512 MiB of weights), Adam
  (two 512 MiB states), 8 batches of 64 × 8192, `max_steps=8`, `AsyncCheckpointIO`, a checkpoint every
  step (`save_top_k=-1`). Each checkpoint holds 1.5 GiB of CUDA tensors and takes about a second to
  write, longer than a step, so saves queue.
- Arms: `bug` (`t.detach().clone()`, the parent commit), `fixed` (the fix commit), and an ablation
  `no_copy` (`t.detach()`, no snapshot) to show the copy is needed.
- Deviations: a small synthetic model instead of the reporter's 15 GB checkpoint; the same mechanism
  and direction.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.99.02; torch 2.9.1+cu128,
  CPython 3.12.8. Run 2026-11-28, one launch per arm.

### Measured impact

Measured without MemSage.

| | Bug (`62e49e02`) | Fixed (`4882f6bd`) | `no_copy` (ablation) |
|---|---|---|---|
| Peak allocated | 14,354.3 MiB | 2,578.3 MiB | 2,578.3 MiB |
| Allocated after each save | 3,602.3 → 14,354.3 MiB, +1,536.0 MiB per pending save | 2,066.3 MiB, flat | 2,066.3 MiB, flat |
| Writes queued after a save (max) | 7 | 4 | 7 |
| Checkpoints holding their save's values | 8 of 8 | 8 of 8 | 1 of 8 |
| `Trainer.fit` | 14.9 s | 11.6 s | 16.6 s |

Without a snapshot only the last checkpoint is right, so removing the copy is not a fix.

### Limitations

- One launch per arm, one small model, one host and torch version; no multi-GPU or distributed
  checkpoint backend.
- The growth depends on the writer being slower than a step.

## Part 2: MemSage report

### Verdict

**Reported.** One `memsage preflight --torch --gpu-capture` run of the bug arm, over its default
five-step window, named the snapshot's allocation site and size once per step:
`plugins/io/async_plugin.py:115 in _clone_tensor`, 1,536.0 MiB (6 × 256.0 MiB, one checkpoint's
weights and Adam states), still live at the next step's optimizer post-hook. It reported no peak copy,
which is right here, because the copy is needed. It did not say the copy belongs on the CPU. Only the
bug arm was run under MemSage, on a development build.

### How it was run

`memsage preflight --torch --gpu-capture` of the bug arm, once, with the default five-step window (the
target is stopped at the window's end). Run on a MemSage development build (`fa631ba8`), before the
change it carries merged on 2026-11-29. The fixed and `no_copy` arms were not run under MemSage.

| | |
|---|---|
| MemSage build | `fa631ba8` (development build) |
| Python | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 |
| Libraries | PyTorch Lightning `62e49e02` |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### What MemSage reported on the bug

| | |
|---|---|
| Headline | `NO VERDICT fixed --steps window`; "Step 2: OPTIMIZER_STATE attributed bytes rose 1,024.0 MiB (8 tensors, including 4 × 256.0 MiB); not seen leaving OPTIMIZER_STATE in a later step comparison" |
| GPU 0 peak | 8,722.3 MiB: OPTIMIZER_STATE 5,120.0, PARAMETER 2,560.0, GRADIENT 512.0, AUTOGRAD_DETAIL 8.1, INPUT 2.0, UNKNOWN 520.1 MiB |
| Evidence | `allocation site step 2 · plugins/io/async_plugin.py:115 in _clone_tensor: 1,536.0 MiB, 6 × 256.0 MiB; allocated since the step-1 post-hook, still live at the step-2 optimizer post-hook, process-wide; covered`, and the same for steps 3 and 4 |
| Peak copies | none (`"groups": []`) |

The window's peak, 8,722.3 MiB, is four pending snapshots (2,066.3 MiB + 4 × 1,536.0 MiB, plus the
step's 512 MiB of temporaries); the 8-step run without MemSage reaches 14,354.3 MiB. The run's text
also reported a potential host-memory leak of 256.0 MiB held through reference cycles at the target's
exit, which is not part of this problem and was not investigated.

### How MemSage points to the problem

The report shows a 1,536.0 MiB allocation made in Lightning's `_clone_tensor` at each step and still
alive a step later, while the window's peak grows. A user sees that checkpoint snapshots, not the
training itself, are piling up on the GPU, and that each is a full checkpoint's worth of tensors. That
leads to the asynchronous writer holding its GPU snapshots until it saves them, and to the upstream fix
of making the snapshot in host memory.

### Control

Not run under MemSage. The fixed arm (CPU snapshot) and the `no_copy` ablation were measured only
without MemSage.

### What the report does and does not say

- It names the line that makes the snapshot, its size, and that it outlives the step.
- It gives no peak-copy advice, which would be wrong: the optimizer writes each snapshot's source in
  place at the next step, the condition under which this build does not count a clone as a redundant
  copy. That this is why no copy was reported is inferred from the rule, not traced.
- It counts the snapshots as the model's own state: OPTIMIZER_STATE 5,120.0 MiB against 1,024 MiB of
  real Adam state, PARAMETER 2,560.0 MiB against 512 MiB of weights. The headline reads as optimizer
  state growing, not as checkpoint copies waiting for the writer.
- It gives no remedy: nothing says the copy belongs on the CPU or is held by a queued write.
- Its peak is the five-step window's, not the full run's.

### Verification record

| Run | Launches | Outcome |
|---|---|---|
| Bug, fixed and `no_copy` arms without MemSage (2026-11-28) | 1 each | reproduced: 14,354.3 vs 2,578.3 MiB; `no_copy` corrupts 7 of 8 checkpoints |
| Bug under `preflight --torch --gpu-capture` (build `fa631ba8`) | 1 valid | `_clone_tensor` site, 1,536.0 MiB per step, steps 2-4; no peak copy |
| Fixed and `no_copy` arms under MemSage | 0 | not run |

The recorded MemSage run is the third launch of the bug arm; the first two gave no GPU analysis (a
temporary-directory path too long for a socket, then a missing MemSage dependency) and are not results.

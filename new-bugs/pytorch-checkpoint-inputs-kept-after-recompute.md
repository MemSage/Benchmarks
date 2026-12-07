# PyTorch: non-reentrant activation checkpointing keeps a region's inputs after recomputing it

[← new-bugs](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | New bug found by MemSage (GPU peak memory: a delayed free) |
| Application | PyTorch `torch.utils.checkpoint` with `use_reentrant=False`: found in verl's FSDP2 engine on torch 2.9.1+cu128, reproduced standalone on 2.14.1+cu130; the code is unchanged on v2.15.0 and `main` |
| Upstream report | [pytorch/pytorch#208325](https://github.com/pytorch/pytorch/issues/208325), open, filed by us after MemSage found it |
| Fix / control | No fix yet. The comparison is a measurement: the same run with each checkpoint frame's saved inputs released right after its recompute |
| MemSage status | Reported |

### Summary

Non-reentrant activation checkpointing saves each checkpointed region's inputs so that it can rerun
the region's forward in backward. The inputs are needed only for that recompute, which runs at the
start of the region's backward, but they stay allocated until the region's whole backward has
finished. When nothing in the region saved the input itself (Qwen3's RMSNorm casts it to float32
first), it is held after its last read through the part of backward where training usually peaks.
The inputs of earlier regions are live at that moment too, but those are still needed for their own
recomputes. Held after its recompute, only the input of the region whose backward is running is
extra; later regions have already freed theirs. In the reproduction this raises every step's peak by
exactly one block input, 128 MiB (2,112.0 MiB vs 1,984.0 MiB above the step's start at steps 2-4),
with bit-identical gradients.

### How MemSage found it

`memsage preflight --torch` on another case,
[verl-model-output-retains-graph](../gpu-dead-references/verl-model-output-retains-graph.md),
reported that case's own bug: micro-batch outputs whose autograd graphs keep 768 MiB. Its warning
about memory held across the step's peak also listed a 128.0 MiB storage that the case does not
explain: allocated at `modeling_qwen3.py:276` (a decoder layer's residual add), last used by
`aten::add` in the forward recomputed in backward, released later in that same backward, holder
unknown. A trace of the allocator's history showed that it is layer 0's output, which is layer 1's
checkpointed input. It is freed from the autograd thread only when layer 1's backward ends, after
layer 1's recompute and after the step's peak. We found no earlier report, so we reported it upstream.

### Root cause

`torch.utils.checkpoint` (non-reentrant) keeps a region's inputs on its frame
(`_CheckpointFrame.save_inputs`, `frame.saved_args` on `main` and 2.14.1; in 2.9.1 they are saved on
a dummy `_NoopSaveInputs` node that the frame refers to). The frame lives as long as the region's
saved-tensor holders do, which in the cases here is until the region's backward ends. Nothing releases the inputs once the recompute has run.

They cannot simply be dropped after the first recompute: a second backward with `retain_graph=True`
recomputes the region again and needs them, and Python code cannot tell whether the current backward
keeps the graph. The issue suggests a new API that tells this, so the inputs can be dropped when the
graph is not kept, or dropping them after the one recompute allowed under `GraphExecGroup`. Both are
offered there as possible directions.

### Reproduction

- Workload: 4 checkpointed blocks (`use_reentrant=False`) on 16384 x 4096 bf16, so one block input
  is 128 MiB. Each block is `x + down(relu(up(rms_norm(x))))`, where `rms_norm` normalises a float32
  copy of `x`; neither it nor the residual add saves `x` for backward, so only the checkpoint keeps
  it. The model trains with SGD for 4 steps (the first is a warm-up). Each step's peak is
  `max_memory_allocated()` over its forward and backward; its gradients are hashed before the
  optimizer step.
- Bug: PyTorch as is. Comparison: each checkpoint frame's saved inputs cleared right after its
  recompute, which measures the peak if they were released after their last use. It is not a fix,
  and not safe with `retain_graph=True`.
- An allocator-history trace of the last step records when each block input is allocated and freed,
  when each region's recompute ends, and where the step's peak is.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.112.07, torch
  2.14.1+cu130, CPython 3.12.8.

### Measured impact

Measured without MemSage. Peaks are above the allocated memory at each step's start.

| | Bug | Inputs released after the recompute |
|---|---|---|
| Step 1 peak | 2,281,702,400 B (2,176.0 MiB) | 2,147,484,672 B (2,048.0 MiB) |
| Steps 2-4 peak | 2,214,593,536 B (2,112.0 MiB) | 2,080,375,808 B (1,984.0 MiB) |
| Gradients | | bit-identical at every step |
| Block 3's input in step 4's trace: allocated / recompute ends / step's peak / freed | events 90 / 172 / 214 / 223 | 90 / 172 / 216 / 175 |

Difference: 134,217,728 B at every step, exactly one block input (6% of the bug's peak). The peak is
in block 3's backward, after its recompute; the bug frees block 3's input only after the peak.

The same comparison elsewhere:

| | Inputs kept | Released after the recompute |
|---|---|---|
| The standalone script in the issue (torch 2.14.1) | 2,816.0 MiB | 2,688.0 MiB (−128.0 MiB), bit-identical gradients |
| verl's engine, 4096 tokens, 3 steps, deterministic mode (torch 2.9.1) | 1,955.97 MiB | 1,924.84 MiB (−31.13 MiB; one layer input is 32 MiB at that length), bit-identical losses, gradients and weights |

In the recorded `preflight` run of the verl case, which uses 16384 tokens per micro-batch, the held input is 128 MiB.

### The other PyTorch finding in the same preflight launch

The same `preflight` launch also warned that FSDP2 held 288.0 MiB of parameters twice: with one rank,
FSDP2 still copies each shard, which is already the whole parameter, at every unshard. That is a known
PyTorch bug, [pytorch/pytorch#201858](https://github.com/pytorch/pytorch/issues/201858) (fix
[PR #202031](https://github.com/pytorch/pytorch/pull/202031), open), so it is not counted here. We
added this case's evidence to that issue. Porting PR #202031 to 2.9.1 lowered verl's peak by exactly
288.0 MiB, with bit-identical results. Both changes together lowered it from 1,955.97 MiB to
1,636.82 MiB (−16%).

### Limitations

- No fixed PyTorch exists; the comparison is a measurement, and the release it measures is not safe
  with `retain_graph=True`.
- One shape and one torch version for the reproduction, one verl configuration; one host and GPU.
- `preflight` was run on the bug only (here and on the verl case).

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` warns that 128.0 MiB of GPU memory stayed allocated across
the peak of step 2 after its last use: storages allocated by the blocks' `aten::add`, last used by
`aten::to` in the forward recomputed in backward, released later in that backward. Those are the
checkpointed inputs of blocks 1-3 ("3 times"). It is the report's only warning. The holder (the
checkpoint frame) is not named, and the remedy's "`del` the name" does not apply, since no name in
the program keeps it. `preflight` was not run on the comparison.

### How it was run

`memsage preflight --torch`, one launch of the bug, 2026-12-05, MemSage built from memsage-core main
`549bcb17a`.

| | |
|---|---|
| Python | CPython 3.12.8 |
| PyTorch | 2.14.1+cu130 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.112.07 |

### memsage preflight report

```text
preflight: WARN
  Model bound automatically: Sequential and SGD (custom loop; the loop calls its Block, Block, Block and Block separately).
  [warn] GPU memory held across a peak after its last use
      128.0 MiB of GPU memory stayed allocated across the peak of step 2 (2,560.1 MiB) after its last observed use:
  128.0 MiB, last used by aten::to in the forward recomputed in backward of step 2; its release was requested in backward of step 2; holder unknown (not searched for after its last use); allocated at workload.py:45 in forward (aten::add) (3 times)
      Checked over 4 steps, to process exit (16.4 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier.
  [pass] GPU memory outside the PyTorch allocator
      No growth in GPU memory the ledger observed outside the PyTorch allocator (families: context, host, linear; 1 device(s) over 1 rank(s); IPC imports and VMM imports not judged: no such call observed), as of step 4.
      Outside the allocator at step 4, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcublas.so.13 16.3 MiB.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 4 steps, to process exit (16.4 s).
      note: IPC imports were not judged: no IPC call was observed in a process with a step window (workers that never bind, such as torch.multiprocessing children, are not observed).
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 4 steps, to process exit (16.4 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (4 in all, 0.26 s per process); those steps ran with this memory freed
```

Key lines:

- `[warn] GPU memory held across a peak after its last use`: `128.0 MiB ... last used by aten::to in
  the forward recomputed in backward of step 2; its release was requested in backward of step 2;
  holder unknown ...; allocated at workload.py:45 in forward (aten::add) (3 times)`. `workload.py:45`
  is the blocks' residual add, so each storage is a block's output, which is the next block's
  checkpointed input.
- `the peak of step 2 (2,560.1 MiB)` is the absolute allocated peak, including the model and the
  input; the table above gives peaks above the step's start (2,112.0 MiB).
- No other warning: the bound loop (`Sequential and SGD`) has no other memory held after its use.

In the verl run where MemSage found it (torch 2.9.1, memsage-core `549bcb17a`), the same check's
first line was the checkpointed input of layer 1:

```text
  [warn] GPU memory held across a peak after its last use
      992.0 MiB of GPU memory stayed allocated across the peak of step 2 (5,714.0 MiB) after its last observed use:
  128.0 MiB, last used by aten::add in the forward recomputed in backward of step 2; its release was requested in backward of step 2; holder unknown (not searched for after its last use); allocated at modeling_qwen3.py:276 in forward (aten::add) (2 times)
```

### How MemSage points to the problem

The warning gives the size, the allocation site and the last use, and says the last use was in a
forward recomputed in backward. A storage made by a block's final add is that block's output, which
the next block reads as its input. A last use in a recompute and a release later in the same
backward, with no holder in the program, point to the checkpoint itself keeping the next block's
input after its recompute. That leads to `torch.utils.checkpoint` and to the upstream report.

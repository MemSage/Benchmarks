# PyTorch: non-reentrant activation checkpointing keeps a region's inputs after recomputing it

[← new-bugs](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | New bug found by MemSage (GPU peak memory: a delayed free) |
| Application | PyTorch `torch.utils.checkpoint` with `use_reentrant=False`: found in verl's FSDP2 engine on torch 2.9.1+cu128, reproduced standalone on 2.14.1+cu130; the code is unchanged on v2.15.0 and `main` |
| Upstream report | [pytorch/pytorch#208325](https://github.com/pytorch/pytorch/issues/208325), open, filed by us after MemSage found it |
| Fix / control | No fix yet. The comparison is a measurement: the same run with each region's saved inputs released right after its recompute |
| MemSage status | Reported |

### Summary

Non-reentrant activation checkpointing saves each checkpointed region's inputs so that it can rerun
the region's forward in backward. The inputs are needed only for that recompute, which runs at the
start of the region's backward, but they stay allocated until the region's whole backward has
finished. When nothing in the region saved the input itself (Qwen3's RMSNorm casts it to float32
first), it is held after its last read through the part of backward where training usually peaks.
Only the region whose backward is running holds its input this way: earlier regions still need theirs
for their own recomputes, and later ones have already freed theirs. So the extra memory is one region
input, whatever the number of layers. In the standalone reproduction it raises the peak by exactly one
block input, 128 MiB (2,816.0 MiB vs 2,688.0 MiB), with bit-identical gradients.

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
(`_CheckpointFrame.save_inputs`, `frame.saved_args` on `main`; a dummy `_NoopSaveInputs` node in
2.9.1). The frame lives as long as the region's saved-tensor holders do, which is until the region's
backward ends. Nothing releases the inputs once the recompute has run.

They cannot simply be dropped after the first recompute: a second backward with `retain_graph=True`
recomputes the region again and needs them, and Python code cannot tell whether the current backward
keeps the graph. The issue suggests a new API that tells this, so the inputs can be dropped when the
graph is not kept, or dropping them after the one recompute allowed under `GraphExecGroup`. Both are
offered there as possible directions.

### Reproduction

- Standalone: 4 checkpointed blocks, each an RMSNorm-like float32 normalisation followed by two
  4096 x 4096 bf16 linears and a residual add, on 16384 tokens (one block input = 128 MiB). Neither
  the float32 cast nor the residual add saves the block's input for backward; only the checkpoint keeps it. One
  warm-up step, then one measured step with PyTorch as is and one with each frame's inputs released
  right after its recompute (patching `_CheckpointFrame.check_recomputed_tensors_match`). Gradients
  are copied to the host and compared.
- verl: the verl case's engine (LoRA r=8, gradient checkpointing with `use_reentrant=False`, FSDP2 on
  one GPU) on a 2-layer Qwen3 with hidden size 4096 and 4096 tokens per micro-batch, 2 micro-batches,
  3 steps, with `torch.use_deterministic_algorithms(True)`. The comparison releases each region's
  saved inputs after its recompute (2.9.1 keeps them on `_NoopSaveInputs`).
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.112.07, CPython 3.12.8.

The standalone script, as posted in the issue:

```python
import torch
import torch.nn as nn
from torch.utils import checkpoint as C

T, H, LAYERS = 16384, 4096, 4  # one block input: T * H * 2 bytes = 128 MiB


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(H, H, bias=False)
        self.down = nn.Linear(H, H, bias=False)

    def forward(self, x):
        # Like an RMSNorm: x is read, but only its float copy is saved for backward
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
        return x + self.down(torch.relu(self.up(h.to(x.dtype))))


def step(model, x):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for p in model.parameters():
        p.grad = None
    h = x
    for block in model:
        h = C.checkpoint(block, h, use_reentrant=False)
    h.float().pow(2).mean().backward()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated(), [p.grad.cpu() for p in model.parameters()]


torch.manual_seed(0)
model = nn.Sequential(*[Block() for _ in range(LAYERS)]).cuda().bfloat16()
x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
step(model, x)  # warm-up

peak, grads = step(model, x)

# Experiment only: drop a region's saved inputs once its recompute is done.
# Not safe with retain_graph=True, where a second backward recomputes again.
check = C._CheckpointFrame.check_recomputed_tensors_match
def check_then_release(self, gid):
    check(self, gid)
    self.saved_args = []
C._CheckpointFrame.check_recomputed_tensors_match = check_then_release

peak_released, grads_released = step(model, x)
print(f"torch {torch.__version__}")
print(f"peak, inputs kept until the region's backward ends: {peak / 2**20:.1f} MiB")
print(f"peak, inputs released after the recompute:          {peak_released / 2**20:.1f} MiB")
print(f"difference: {(peak - peak_released) / 2**20:.1f} MiB")
print("gradients identical:", all(torch.equal(a, b) for a, b in zip(grads, grads_released)))
```

### Measured impact

Measured without MemSage. Peaks are `torch.cuda.max_memory_allocated()` per step.

| | Inputs kept (as is) | Released after the recompute |
|---|---|---|
| Standalone, torch 2.14.1+cu130 | 2,816.0 MiB | 2,688.0 MiB (−128.0 MiB, one block input) |
| Standalone gradients | | bit-identical |
| verl, torch 2.9.1+cu128, steps 2-3 | 1,955.97 MiB | 1,924.84 MiB (−31.13 MiB; one layer input is 32 MiB at 4096 tokens) |
| verl losses, gradients and final weights over 3 steps | | bit-identical (the baseline is bit-identical to itself in deterministic mode) |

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
- One standalone shape and one verl configuration; one host and GPU.
- `preflight` was run on the verl case's bug arm only.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` warns that memory stayed allocated across step 2's peak
after its last use. Its first line is the checkpointed input: 128.0 MiB, last used by `aten::add` in
the forward recomputed in backward, released in that same backward, allocated at
`modeling_qwen3.py:276`. The holder is not named (PyTorch's checkpoint frame), and the remedy's
"`del` the name" does not apply, since no name in the program keeps it. The other lines are the verl
case's own bug, which the same warning names with its holder. `preflight` was not run on the
comparison.

### How it was run

`memsage preflight --torch --steps 3`, one launch of the verl case's bug program, 2026-12-05, MemSage
built from memsage-core main `549bcb17a`.

| | |
|---|---|
| Python | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.112.07 |

### memsage preflight report

The checks part of the report:

```text
preflight: WARN
  Model bound automatically: FSDPPeftModelForCausalLM and AdamW (custom loop).
  [warn] GPU memory held only by dead Python references
      384.0 MiB is held only by locals the code does not read again, forward of step 3, at 2,762.7 MiB (514.0 MiB below the forward peak, 3,276.7 MiB):
  query_states (128.0 MiB)  in transformers: modeling_qwen3.py:229 in Qwen3Attention.forward, held until the function returns; held inside transformers, reached from transformer_impl.py:1272 in FSDPEngineWithLMHead.forward_step
    last read or written by scaled_dot_product_attention in forward of step 3
  key_states (128.0 MiB)  in transformers: modeling_qwen3.py:229 in Qwen3Attention.forward, held until the function returns; held inside transformers, reached from transformer_impl.py:1272 in FSDPEngineWithLMHead.forward_step
    last read or written by scaled_dot_product_attention in forward of step 3
  value_states (128.0 MiB)  in transformers: modeling_qwen3.py:229 in Qwen3Attention.forward, held until the function returns; held inside transformers, reached from transformer_impl.py:1272 in FSDPEngineWithLMHead.forward_step
    last read or written by scaled_dot_product_attention in forward of step 3
  batch_num_tokens (0.0 MiB)  transformer_impl.py:643 in FSDPEngine.forward_backward_batch, held until the function returns
    last read or written by item outside forward, backward and the optimizer step of step 3
  loss (0.0 MiB)  transformer_impl.py:643 in FSDPEngine.forward_backward_batch, reassigned at line 643
    last read or written by isfinite in backward of step 3
      Checked over 3 steps (6 min 11 s).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [warn] GPU memory held across a peak after its last use
      992.0 MiB of GPU memory stayed allocated across the peak of step 2 (5,714.0 MiB) after its last observed use:
  128.0 MiB, last used by aten::add in the forward recomputed in backward of step 2; its release was requested in backward of step 2; holder unknown (not searched for after its last use); allocated at modeling_qwen3.py:276 in forward (aten::add) (2 times)
  128.0 MiB, last used by detach in backward of step 2; its release was requested outside forward, backward and the optimizer step of step 3; held by the autograd graph of output_lst[2]['model_output']['log_probs'] (transformer_impl.py, in FSDPEngine.forward_backward_batch); allocated by aten::_to_copy (3 times)
  128.0 MiB, last used by aten::add in the forward recomputed in backward of step 2; its release was requested outside forward, backward and the optimizer step of step 3; held by the autograd graph of output_lst[2]['model_output']['log_probs'] (transformer_impl.py, in FSDPEngine.forward_backward_batch); allocated at modeling_qwen3.py:371 in forward (aten::resize_) (3 times)
  and 1 more
      Checked over 3 steps (6 min 11 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier. Where an output's autograd graph keeps it, freeing the output is not needed: store its detach(), and drop other references to the graph (such as the loss), if no later backward needs the graph. Where no holder is named and the last use was in backward: an output stored with its autograd graph (a loss, logits or log-probabilities appended to a list) can keep it. If no later backward needs the graph, store its detach() and drop other references to the graph, such as the loss. Where several storages of one kind were last used in backward and released later, not by autograd, something else kept them until then: the program's own hook, callback or a variable still referring to them, or a sharding library (FSDP, DeepSpeed ZeRO-3) whose reduce buffers, casts or gathered parameters stay allocated after their last use until a backward hook, a callback at the end of backward or its step frees them. MemSage does not see which. For a library's, check its settings that keep them (a separate reduce dtype, resharding, a limit on live parameters) and whether a newer release frees them after use. A retained autograd graph keeps its saved tensors the same way.
  [warn] FSDP2 parameters held twice by an unshard copy
      288.0 MiB of FSDP2 parameters held twice at the end of `base_model.model.model.layers.0`'s forward (every group unsharded at that moment, not only that module's): 13 parameters whose shard is already the whole parameter (a shard group of size 1), copied by FSDP's unshard into a new buffer with the same dtype and device (`base_model.model.model.embed_tokens.weight`, 64.0 MiB; `base_model.model.model.layers.0.self_attn.q_proj.base_layer.weight`, 32.0 MiB; `base_model.model.model.layers.0.self_attn.k_proj.base_layer.weight`, 32.0 MiB; …). A group that FSDP reshards after forward is copied again for its backward.
      -> FSDP2 copies a shard at every unshard even when the shard is the whole parameter (PyTorch issue #201858). With one rank, run the model unwrapped, or with `DistributedDataParallel` in place of `replicate()`. Under `fully_shard`, a shard group of size 1 does not shard: shard over more ranks, or drop the wrapper on that dimension.
  [pass] Requested optimizations that did not run
      Attention ran a fused backend: aten::_scaled_dot_product_efficient_attention (16 calls). The forward's products ran on bfloat16: aten::mm (344 calls). Checkpointing recomputed in backward: aten::linear (672 calls), aten::as_strided (576 calls), aten::transpose (464 calls), aten::view (400 calls).
      Checked over 3 steps (6 min 11 s).
      note: torch 2.9.1+cu128 was observed, but the check was tested with torch 2.14.
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 3 (rank 0): NCCL 388.0 MiB, libcublas.so.12 16.3 MiB.
      Where it was allocated:
        NCCL 384.0 MiB in 192 allocations at initChannel (channel.cc:42, 45, 56) <- setupChannel (init.cc:602) <- initTransportsRank (init.cc:1151)
        NCCL 4.0 MiB in 2 allocations at devCommSetup (init.cc:447, 449) <- initTransportsRank (init.cc:1255) <- ncclCommInitRankFunc (init.cc:1449)
        libcublas.so.12 16.3 MiB in 6 allocations (no symbols)
      Checked over 3 steps (6 min 11 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
      note: rank 0: 1 NCCL communicator with one rank holds 388.0 MiB of device memory on cuda:0 in a world of one rank, as of step 3: NCCL releases up to 2.32 give every one-rank communicator this cost; one with NVIDIA/nccl 75cf8f6f makes it cheap
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 3 steps (6 min 11 s).
      note: MemSage ran a garbage collection at every step boundary of the window (3 in all, 0.73 s per process); those steps ran with this memory freed
      note: 4 of the program's own collections reached 1.0 MiB only with other threads' frees, which are not counted (260.1 MiB freed by other threads over the collections measured per thread)
  [skip] 1 check not decided (why: --json): Losses, gradients and parameter updates with no learning signal
```

Key lines:

- `128.0 MiB, last used by aten::add in the forward recomputed in backward of step 2; its release was
  requested in backward of step 2; holder unknown ...; allocated at modeling_qwen3.py:276`: the
  checkpointed input of layer 1.
- `[warn] FSDP2 parameters held twice by an unshard copy`: the known FSDP2 bug (PyTorch #201858).

### How MemSage points to the problem

The warning gives the size, the allocation site and the last use, and says the last use was in a
forward recomputed in backward. A storage made by a decoder layer's final add is that layer's output,
which the next layer reads as its input. A last use in a recompute and a release later in the same
backward, with no holder in the program, point to the checkpoint itself keeping the next layer's
input after its recompute. That leads to `torch.utils.checkpoint` and to the upstream report.

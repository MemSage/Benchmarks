# New bugs found by MemSage

Bugs that MemSage found and that had not been reported before. Each one was traced to its cause, checked
against the upstream issues and pull requests, and reported upstream by us. Each file follows the same
two parts as the other cases: the problem analysis, then MemSage's report.

3 cases.

[All results](../README.md)

| Application | Case | Problem | Upstream | What MemSage reported |
|---|---|---|---|---|
| DeepSpeed 0.19.9 (ZeRO-3); also 0.20.2 and master | [deepspeed-zero3-frozen-linear-input-kept](deepspeed-zero3-frozen-linear-input-kept.md) | DeepSpeed's ZeRO-3 linear saves its input for backward even when the weight is frozen and backward never uses it, so every frozen linear layer keeps its input until its backward: 6,476.3 MiB peak vs 4,620.3 MiB with the fix. | [deepspeedai/DeepSpeed#9233](https://github.com/deepspeedai/DeepSpeed/issues/9233), filed by us; fix [PR #9234](https://github.com/deepspeedai/DeepSpeed/pull/9234) open | `preflight --torch --steps 8` (bug only): 1,536.0 MiB of GELU outputs held across the backward peak after their last use by `LinearFunctionForZeroStage3`; `run --torch`: exact peaks, the GELU outputs a 1,536.0 MiB site on the bug only |
| PyTorch 2.14.1 (CUDA graphs, `while_loop`); unchanged on `main` | [pytorch-cudagraph-while-loop-carried-input-kept](pytorch-cudagraph-while-loop-carried-input-kept.md) | A CUDA-graph capture of `while_loop` clones its carried inputs but keeps the originals allocated until the call returns, across the body's capture: capture peak 560.0 MiB vs 432.0 MiB with the 128 MiB input released after its clone, bit-identical results. | [pytorch/pytorch#208324](https://github.com/pytorch/pytorch/issues/208324), filed by us; no fix yet | `preflight --torch` (bug only): 128.0 MiB allocated by `aten::zeros`, last used by `aten::clone`, held across the run's peak; holder not named |
| PyTorch 2.14.1 (`torch.utils.checkpoint`, non-reentrant), found in verl on 2.9.1; unchanged on `main` | [pytorch-checkpoint-inputs-kept-after-recompute](pytorch-checkpoint-inputs-kept-after-recompute.md) | Activation checkpointing keeps a region's inputs until the region's backward ends, although only its recompute needs them, so the input stays allocated after its last read, through the backward's peak: 2,112.0 MiB vs 1,984.0 MiB at steps 2-4 with the inputs released after the recompute (4 checkpointed blocks, one 128 MiB block input), bit-identical gradients. | [pytorch/pytorch#208325](https://github.com/pytorch/pytorch/issues/208325), filed by us; no fix yet | `preflight --torch` (bug only): 128.0 MiB allocated by the blocks' `aten::add`, last used by `aten::to` in the forward recomputed in backward, held across step 2's peak; holder not named. Found by the same warning on the verl case |

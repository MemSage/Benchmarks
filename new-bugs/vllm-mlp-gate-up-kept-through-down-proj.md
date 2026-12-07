# vLLM: MLPs keep `gate_up` alive through `down_proj` in eager mode

[← new-bugs](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | New bug found by MemSage (GPU peak memory: a delayed free) |
| Application | vLLM 0.28.0 in eager mode (`Qwen2MLP`, which Qwen3 also uses), torch 2.13.0+cu130; the issue also measured it on vLLM 0.34.0 and found the code on `main` (`a430165`) |
| Upstream report | [vllm-project/vllm#72301](https://github.com/vllm-project/vllm/issues/72301), open, filed by us after MemSage found it |
| Fix / control | No fix merged. Two open PRs from other contributors, [#72308](https://github.com/vllm-project/vllm/pull/72308) (`qwen3.py` only) and [#72312](https://github.com/vllm-project/vllm/pull/72312) (the 37 files of the issue and 32 more). The control is the issue's proposed change, `Qwen2MLP.forward` rebinding `x` as `llama.py` does, patched in the same process |
| MemSage status | Detected |

### Summary

Many of vLLM's model MLPs keep the output of their first projection, `gate_up`, in a local until
`forward` returns. Its last reader is the activation, but in eager mode it stays allocated while
`down_proj` allocates its own output. Where the MLP sets the forward's peak, that peak is higher by one
`down_proj` output, and vLLM's start-up profile, which measures it, gives the KV cache that much less
memory. With Qwen2.5-0.5B-Instruct at 8,192 batched tokens the profiled peak activation is 284.0 MiB
against 270.0 MiB with `x` rebound, exactly one `down_proj` output (14.0 MiB), and the KV cache gets
77,020 blocks instead of 77,095, with identical greedy outputs. With `torch.compile` (vLLM's default)
the issue's runs showed no difference.

### How MemSage found it

A 2026-12-06 rerun of `memsage preflight --torch` on another case,
[vllm-warning-once-exception-pins-llm](../inference-serving/vllm-warning-once-exception-pins-llm.md)
(vLLM 0.27.1, `enforce_eager=True`, `gpu_memory_utilization=0.2`; that page shows the case's earlier
run), warned that 152.0 MiB of GPU memory stayed allocated across the peak of call 3 (6,227.7 MiB)
after its last use by `_C::silu_and_mul`. That is not that case's bug. 152.0 MiB is `gate_up` at 8,192
tokens (8,192 x 2 x 4,864 x 2 B for Qwen2.5-0.5B in bf16), and `silu_and_mul` is the MLP's activation,
which led to `Qwen2MLP.forward`. No earlier report was found in vLLM's issues, so we reported it
upstream.

### Root cause

`Qwen2MLP.forward` in `vllm/model_executor/models/qwen2.py` (lines 110-114 in 0.28.0):

```python
def forward(self, x):
    gate_up, _ = self.gate_up_proj(x)
    x = self.act_fn(gate_up)      # last use of gate_up
    x, _ = self.down_proj(x)      # gate_up is still allocated here
    return x
```

The local `gate_up` refers to the `[tokens, 2 x intermediate]` tensor until `forward` returns. Without
it, the MLP peaks during the activation (`gate_up` plus the activation's output); with it, the
`down_proj` output (`tokens x hidden_size x 2 B` in bf16) comes on top of both. `llama.py` rebinds one
name instead and does not have the problem:

```python
def forward(self, x):
    x, _ = self.gate_up_proj(x)
    x = maybe_fused_act_quant(self.act_fn, x, self.down_proj)
    x, _ = self.down_proj(x)
    return x
```

The `gate_up, _ = self.gate_up_proj(...)` pattern is in 43 files under `model_executor/models/` in vLLM
0.28.0 and, by the issue's count, 37 on `main` (`a430165`). The proposed change is to rebind `x` (or
`del gate_up` after the activation); the outputs are unchanged.

### Reproduction

- Workload: the issue's script. Offline `LLM(Qwen/Qwen2.5-0.5B-Instruct, enforce_eager=True,
  max_model_len=4096, max_num_batched_tokens=8192, seed=0)` in one process
  (`VLLM_ENABLE_V1_MULTIPROCESSING=0`), then greedy generation of two prompts. vLLM's own profile result
  is recorded by wrapping `memory_profiling` in `gpu_worker`. The measure is `transient_peak_headroom`,
  the peak activation memory the profile reserves, and the KV cache's block count.
- Bug: vLLM 0.28.0's `Qwen2MLP.forward` as is. Control: `Qwen2MLP.forward` replaced at start by the
  version that rebinds `x` (720 calls of it recorded in the control, none in the bug).
- `gpu_memory_utilization` is 0.5, the issue's, for the measurement, and 0.2, the setting of the run
  that found it, for `preflight`.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.112.07, vLLM 0.28.0, torch
  2.13.0+cu130, CPython 3.12.8.

### Measured impact

Measured without MemSage, one launch each, `gpu_memory_utilization=0.5`.

| | Bug (`gate_up` kept) | Control (`x` rebound) |
|---|---|---|
| `transient_peak_headroom` | 297,801,216 B (284.0 MiB) | 283,121,152 B (270.0 MiB) |
| `non_kv_cache_memory` | 1,700,795,904 B | 1,686,115,840 B |
| Weights | 996,096,512 B | 996,096,512 B |
| KV cache | 77,020 blocks (1,232,320 tokens) | 77,095 blocks (1,233,520 tokens) |
| Greedy outputs (two prompts) | reference | identical |

Difference: 14,680,064 B (14.0 MiB), exactly one `down_proj` output (8,192 x 896 x 2 B), 4.9% of the
bug's peak activation, and 75 KV-cache blocks (1,200 tokens). These are the issue's numbers for vLLM
0.28.0. The saving grows with `max_num_batched_tokens` and `hidden_size`: the issue measured 64.0 MiB
with Qwen3-0.6B at 32,768 tokens on vLLM 0.34.0, and none at 8,192 tokens, where the MLP does not set
the peak.

### Limitations

- One model (Qwen2.5-0.5B-Instruct), one vLLM release (0.28.0), 8,192 batched tokens, one GPU, one
  launch per arm and stage. The issue's vLLM 0.34.0 / Qwen3-0.6B measurements were not rerun here.
- The control is the issue's proposed change patched in at start, not a vLLM release.
- Eager mode only; `torch.compile` was not run here.

## Part 2: MemSage report

### Verdict

**Detected**, at `gpu_memory_utilization=0.2`. On the bug, `memsage preflight --torch` warns that a
152.0 MiB block stayed allocated across the peak of call 3 (6,228.2 MiB) after its last use by
`_C::silu_and_mul`, allocated by the linear layer's `aten::mm`, holder unknown. That is `gate_up`. On
the control, run the same way on the same build, the report has no such block; the same check warns
there only about the KV-cache blocks, which the bug's report also lists. Two caveats:

- The report does not name `gate_up`, the MLP or `qwen2.py` ("holder unknown"); it gives the size, the
  allocating op and the last reader. The link to `Qwen2MLP.forward` is from reading the code, and its
  remedy is the generic "`del` the name that keeps it".
- At the issue's `gpu_memory_utilization=0.5` there is no warning about it. The check records the same
  152.0 MiB hold, but the peak it crosses, that of call 3 (16,636,964,068 B, 15,866.2 MiB), includes the larger KV
  cache, and
  159,383,552 B is 0.96% of it, under the check's 1%-of-peak threshold. At 0.2 the peak is
  6,530,723,044 B and the hold is 2.4% of it.

### How it was run

`memsage preflight --torch -o CAPTURE workload.py --variant {bug,release} --gpu-memory-utilization 0.2
--pace 2 --output X.json`, one launch per arm, 2026-12-07, with MemSage built from memsage-core main
`205f66e37`; then `memsage report` on each capture. The control's launch used the same build,
environment and arguments. The bug was also run once at `--gpu-memory-utilization 0.5`. No optimizer
step is seen in vLLM, so the check judges vLLM's calls ("Checked over 0 steps, to process exit").

| | |
|---|---|
| Python | CPython 3.12.8 |
| PyTorch | 2.13.0+cu130 |
| Libraries | vLLM 0.28.0 |
| Model | Qwen2.5-0.5B-Instruct, bf16, eager, in-process engine |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.112.07 |

### memsage preflight report

Bug at 0.2, `memsage report <capture>`, its preflight section (the per-process sections that follow
are cut):

```text
preflight: WARN
  [warn] GPU memory held across a peak after its last use
      152.0 MiB of GPU memory stayed allocated across the peak of call 3 (6,228.2 MiB) after its last observed use:
  152.0 MiB, last used by _C::silu_and_mul in call 3; its release was requested in call 3; holder unknown; allocated at parameter.py:126 in __torch_function__ (aten::mm)
Still allocated at the end of the window, with no use observed across a later step's peak (a later use is possible):
  200.1 MiB, not used since _vllm_fa2_C::varlen_fwd in call 4; held by item 21 of a list; allocated at attn_utils.py:214 in _allocate_kv_cache (aten::zeros)
  200.1 MiB, not used since _vllm_fa2_C::varlen_fwd in call 4; held by item 20 of a list; allocated at attn_utils.py:214 in _allocate_kv_cache (aten::zeros)
  200.1 MiB, not used since _vllm_fa2_C::varlen_fwd in call 4; held by item 19 of a list; allocated at attn_utils.py:214 in _allocate_kv_cache (aten::zeros)
  and 13 more
      Checked over 0 steps, to process exit.
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier. Storages still allocated at the window's end with no use observed across a later step's peak: if one is not needed again, drop the entry or name that keeps it once it has been used, or keep a smaller summary (a detach(), an item(), a CPU copy). If it is needed later (evaluation data, a cache read at the end), this is expected. A use inside a custom CUDA kernel is not seen.
  Potential leak at vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so (torch::stable::new_empty(torch::stable::Tensor const&,
  c10::HeaderOnlyArrayRef<long>, std::optional<c10::ScalarType>,...): grew 788.5 KiB over 57.522 s (pid 2212900)
  Potential leak at Conversion/TritonGPUToLLVM/ElementwiseOpToLLVMBase.h:169
  (mlir::triton::gpu::ElementwiseOpConversion<mlir::arith::XOrIOp,
  mlir::LLVM::XOrOp>::createDestOps(mlir::arith::XOrIOp, mlir::arith::XOrIOpAdaptor, mlir::ConversionPatternRewriter&,
  mlir::Type, mlir::triton::gpu::MultipleOperandsRange, mlir::Location) const): grew 116.1 KiB over 60.279 s (pid
  2212900)
  Potential leak at Conversion/TritonGPUToLLVM/ElementwiseOpToLLVMBase.h:169
  (mlir::triton::gpu::ElementwiseOpConversion<mlir::arith::MulIOp,
  mlir::LLVM::MulOp>::createDestOps(mlir::arith::MulIOp, mlir::arith::MulIOpAdaptor, mlir::ConversionPatternRewriter&,
  mlir::Type, mlir::triton::gpu::MultipleOperandsRange, mlir::Location) const): grew 55.6 KiB over 60.279 s (pid
  2212900)
```

Control at 0.2, the same command with `--variant release` (the same three `Potential leak` lines
follow, cut):

```text
preflight: WARN
  [warn] GPU memory held across a peak after its last use
      4,817.2 MiB of GPU memory was still allocated at the end of the window with no use observed since before the peak of call 6 (6,155.1 MiB); a later use is possible:
  200.7 MiB, not used since _vllm_fa2_C::varlen_fwd in call 4; held by item 23 of a list; allocated at attn_utils.py:214 in _allocate_kv_cache (aten::zeros)
  200.7 MiB, not used since _vllm_fa2_C::varlen_fwd in call 4; held by item 22 of a list; allocated at attn_utils.py:214 in _allocate_kv_cache (aten::zeros)
  200.7 MiB, not used since _vllm_fa2_C::varlen_fwd in call 4; held by item 19 of a list; allocated at attn_utils.py:214 in _allocate_kv_cache (aten::zeros)
  and 13 more
      Checked over 0 steps, to process exit.
      -> Storages still allocated at the window's end with no use observed across a later step's peak: if one is not needed again, drop the entry or name that keeps it once it has been used, or keep a smaller summary (a detach(), an item(), a CPU copy). If it is needed later (evaluation data, a cache read at the end), this is expected. A use inside a custom CUDA kernel is not seen.
```

Bug at the issue's 0.5: the same check warns only about the KV-cache blocks ("14,441.2 MiB of GPU
memory was still allocated at the end of the window with no use observed since before the peak of call
6 (15,779.1 MiB)"), and nothing about the 152.0 MiB block.

In `memsage report --json` the check's held-across-peak findings for the bug at 0.2 include the
152.0 MiB block (159,383,552 B, last used by `_C::silu_and_mul`, across a 6,530,723,044 B peak); the
control's findings have no such block. The findings of both arms also list 14.0 MiB holds, under the
check's warning size, and the bug's a 9.5 MiB one last used by `_C::silu_and_mul` in call 4; neither
is warned about.

Key lines:

- `152.0 MiB ... across the peak of call 3 (6,228.2 MiB)`: the size of `gate_up` at 8,192 tokens,
  held across the profile run's peak.
- `last used by _C::silu_and_mul in call 3`: the MLP's activation, `act_fn(gate_up)`, the tensor's last
  reader.
- `allocated at parameter.py:126 in __torch_function__ (aten::mm)`: the matmul of a vLLM linear layer,
  here `gate_up_proj`.
- `holder unknown`: the report does not say that the local `gate_up` in `Qwen2MLP.forward` keeps it.
- `not used since _vllm_fa2_C::varlen_fwd ... _allocate_kv_cache`: the KV-cache blocks, in both arms
  and at both settings; they are needed later, not this bug.
- `Potential leak at ... _vllm_fa2_C ...` and the two Triton compiler lines: small native growths in
  both arms, not this bug.

### How MemSage points to the problem

The warning gives the size, the op that allocated the block and the op that last read it. In this
model 152.0 MiB at 8,192 tokens is exactly `[tokens, 2 x intermediate]` in bf16, allocated by a linear
layer and last read by `silu_and_mul`: that is `gate_up`, the input of the MLP's activation. A tensor
whose last reader is the activation but which stays allocated across the peak means something keeps
it after the activation, and the MLP's `forward` keeps it in the local `gate_up` while `down_proj`
runs. The report does not name that local, and at the issue's KV-cache setting it does not warn, so
finding the cause took reading the code and the measurement above.

# Unsloth: `load_in_4bit` leaves the fused MoE expert weights in bf16

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | unsloth 2026.6.1 with unsloth_zoo 2026.6.1, transformers 5.3.0, PEFT 0.21.0, bitsandbytes 0.50.2, torch 2.11.0+cu130 |
| Upstream report | [unslothai/unsloth#5344](https://github.com/unslothai/unsloth/issues/5344) (closed 2026-10-11): the MoE comments of the thread |
| Fix / control | [unsloth-zoo PR #659](https://github.com/unslothai/unsloth-zoo/pull/659) "[MoE] Quantisation support and patches: Bnb and FP8" (merge `9adee937`, first released in unsloth_zoo 2026.6.2); the control is unsloth_zoo 2026.6.2 with the same unsloth wheel |
| MemSage status | Reported (the fixed control was not run on the build that reported it) |

### Summary

A user asks Unsloth for a 4-bit QLoRA load of a mixture-of-experts model (`load_in_4bit`). The
attention projections are quantized, but the expert weights, almost the whole model, stay in bf16.
The model reports `is_loaded_in_4bit = True`, and no warning or output line says that the request
was only partly applied. Asked for: 4-bit base weights. Got: 4-bit attention, bf16 experts.

### Root cause

In Transformers 5 the experts of a layer are two fused 3D parameters of a module that is not an
`nn.Linear` (`transformers/models/qwen3_moe/modeling_qwen3_moe.py`, 5.3.0):

```python
class Qwen3MoeExperts(nn.Module):
    def __init__(self, config):
        ...
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
```

The bitsandbytes integration replaces `nn.Linear` modules only, so a 4-bit load leaves these
parameters in their load dtype, and unsloth 2026.6.1 adds nothing for them. The fix patches the
Transformers bitsandbytes quantizer so that `gate_up_proj` and `down_proj` of an experts module load
as `Params4bit`, and dequantizes them in the MoE forward pass.

### Reproduction

- A randomly initialized Qwen3-MoE (2 layers, 32 experts per layer, hidden size 1024; 413,210,112
  parameters, 826,420,224 B in bf16, of which 805,306,368 B are expert weights), saved as a local
  safetensors folder. The reported `gemma-4-26B-A4B` has the same fused expert layout; Transformers
  5.3.0 has no Gemma-4 model.
- `FastLanguageModel.from_pretrained(..., load_in_4bit=True)`, requested by the command's
  `--load_in_4bit` as in Unsloth's CLI; LoRA on `q_proj`, `k_proj`, `v_proj`, `o_proj`, so the
  experts are frozen base weights; 3 training steps on random tokens.
- Control: unsloth_zoo 2026.6.2, the first release with the fix; the unsloth wheel and everything
  else are the same.
- Environment: NVIDIA RTX PRO 4500 Blackwell, CPython 3.12.15, torch 2.11.0+cu130.

### Measured impact

Without MemSage, 3 launches per arm, identical within each arm:

| Arm | Expert tensors | Expert bytes | Allocated by the load | × bf16 size |
|---|---|---|---|---|
| bug: unsloth_zoo 2026.6.1 | **4 plain `Parameter`, bf16** | **805,306,368 B** | **813,991,936 B** | 0.985 |
| fixed: unsloth_zoo 2026.6.2 | 4 `Params4bit` | 201,326,592 B | 216,410,112 B | 0.262 |

The load allocates 3.76 times the control's memory. Nothing fails and nothing warns.

### Limitations

- One small model with random weights, one GPU, three training steps. The reported Gemma-4 model
  (about 46 GB against 14.27 GB with the fix, by the maintainer) was not run.
- The fix lowers the memory the weights occupy, not the peak of a training step at this size: the
  fixed arm dequantizes expert weights in the forward pass, and its step peak is higher (1,559,811,584 B
  against 952,434,688 B).
- MemSage sees the request because it is on the command line. A notebook that passes
  `load_in_4bit=True` in Python gives MemSage's request scan nothing to read.
- The issue's title report (Unsloth Studio on Windows) is a different matter, memory spill-over by
  the maintainer's analysis, and is not reproduced here.

## Part 2: MemSage report

### Verdict

**Reported.** Under `memsage preflight --torch`, the LoRA check (E8, "LoRA setup and
trainability") warns on the bug that 4 frozen base parameter stacks, the experts, are 0.8 GiB of
plain bf16 while the command asked for 4-bit and the other base weights are 4-bit. The fixed
control was not run on this build, so false alarms on it were not checked. Earlier MemSage builds
did not report this case: E8 compared the request only with the base weights of the LoRA targets,
which are 4-bit here.

### How it was run

`memsage preflight --torch --no-auto-bind --contract intent-attention.json --steps 4 --seconds 480`
on the workload, which binds the model and optimizer itself. The contract is the case's E8 intent
(adapter `default`, targets `q_proj`, `k_proj`, `v_proj`, `o_proj`); it declares no
`base_quantization`. One launch of the bug, 2026-12-07, through the case's own harness. Its pass
criteria were frozen before this finding's code existed. An amendment, written after the launch, adds
the code and nothing else; with it, the harness scores the launch's recorded output as detected. The
launch was not rerun.

| | |
|---|---|
| MemSage | built from memsage-core `main` at `205f66e37` (2026-12-07), which includes PR #1351, GPU analysis built in |
| Python | CPython 3.12.15 |
| PyTorch | 2.11.0+cu130 |
| Libraries | unsloth 2026.6.1, unsloth_zoo 2026.6.1, transformers 5.3.0, PEFT 0.21.0, bitsandbytes 0.50.2 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### memsage run report

Not run for this case on this build.

### memsage preflight report

Bug (unsloth_zoo 2026.6.1), the end of the launch's output, with the output directory written as
`<output>`:

```text
preflight: WARN
  [warn] LoRA setup and trainability
      Base-weight precision findings were observed; base weights quantized (plain bf16 + bnb_nf4, 0.8 GiB).
        stacked base parameters: expected quantized base weights (bnb_fp4, bnb_nf4) (argv:4 load_in_4bit), found 4 frozen base parameter stacks plain bf16, 0.8 GiB (model.layers.0.mlp.experts.gate_up_proj, model.layers.0.mlp.experts.down_proj, model.layers.1.mlp.experts.gate_up_proj, model.layers.1.mlp.experts.down_proj); other base weights are quantized (bnb_nf4). bitsandbytes replaces nn.Linear modules only, so a fused parameter stack (MoE experts, for example) keeps its load dtype: use a loader that quantizes these parameters, or declare base_quantization if this is intended.
      Checked over 3 steps (3 microsteps, 4 min 44 s).
      Not checked: LoRA setup — some LoRA paths were not observed.
  [pass] Requested optimizations that did not run
      Attention ran a fused backend: aten::_scaled_dot_product_efficient_attention (6 calls).
      Checked over 3 steps (3 microsteps, 4 min 44 s).
      Not checked: requested optimizations — compiled code ran, and what its kernels do is not observed.
      Not checked: requested optimizations — the operator observer failed or reached a limit, so an operator it did not see may have run.
      note: torch 2.11.0+cu130 was observed, but the check was tested with torch 2.14.
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 3 (rank 0): libcublas.so.13 16.3 MiB.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 3 steps (3 microsteps, 4 min 44 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 3 steps (3 microsteps, 4 min 44 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (3 in all, 1.02 s per process); those steps ran with this memory freed
preflight advisory reports: <output>
```

Key lines:

- `stacked base parameters: expected quantized base weights (bnb_fp4, bnb_nf4) (argv:4
  load_in_4bit), found 4 frozen base parameter stacks plain bf16, 0.8 GiB`: E8's finding
  `LORA_BASE_QUANT_PARTIAL`. `argv:4` points at the `--load_in_4bit` argument of the training
  command. The four stacks are named: `gate_up_proj` and `down_proj` of the experts of both layers.
- `other base weights are quantized (bnb_nf4)`: the request was applied, but only in part, which is
  what makes this a partial quantization and not an ignored flag.
- `Not checked: LoRA setup — some LoRA paths were not observed`: coverage of the LoRA part of E8 is
  partial; the base-precision comparison ran on the bound model.

### How MemSage points to the problem

The command asked for 4-bit weights, and MemSage names the four expert parameters that stayed in
bf16 and the 0.8 GiB they hold. Its advice, "bitsandbytes replaces nn.Linear modules only, so a fused
parameter stack (MoE experts, for example) keeps its load dtype: use a loader that quantizes these
parameters", is the root cause, and the fix is such a loader.

# Axolotl: `adapter: lora` silently ignores `load_in_4bit: true`

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | Axolotl 0.13.2 (tag `v0.13.2`, `faed3905`) with Transformers 4.57.6, PEFT 0.18.1, TRL 0.27.0, bitsandbytes 0.49.1, DeepSpeed 0.19.7 |
| Upstream report | None found: the behaviour is Axolotl's rule, not a filed bug. Related: [axolotl#1108](https://github.com/axolotl-ai-cloud/axolotl/issues/1108) (DPO with plain LoRA runs out of memory), [axolotl#3374](https://github.com/axolotl-ai-cloud/axolotl/issues/3374) (QLoRA apparently loaded unquantized under Transformers 5) |
| Fix / control | The same configuration with `adapter: qlora` (one-line change; `load_in_4bit: true` kept) |
| MemSage status | Reported |

### Summary

A DPO configuration for Qwen2.5-14B asks for 4-bit base weights (`load_in_4bit: true`) but sets
`adapter: lora` instead of `adapter: qlora`. Axolotl 0.13.2 builds a 4-bit `BitsAndBytesConfig`
only for `qlora`, so the base model loads as plain bf16: 29.54 GB (27.51 GiB) of frozen weights on
the GPU instead of 9.72 GB (9.05 GiB). Peak allocated CUDA memory is 29,911 MiB against 11,800 MiB
with `qlora`. No error or warning mentions quantization. On the 32 GiB test GPU the bug fits with
under 0.5 GiB of headroom; a larger batch, longer sequence or smaller GPU runs out of memory.

### Root cause

In `src/axolotl/loaders/model.py` (v0.13.2), the 4-bit branch requires `qlora`:

```python
elif self.cfg.adapter == "qlora" and self.cfg.load_in_4bit:
    bnb_config = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", ...}
    self.model_kwargs["quantization_config"] = BitsAndBytesConfig(**bnb_config)
elif self.cfg.adapter == "lora" and self.cfg.load_in_8bit:
    self.model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
```

With `adapter: lora` only `load_in_8bit` is honoured; `load_in_4bit: true` reaches no branch and
nothing reports that it was dropped.

### Reproduction

- The full Qwen2.5-14B architecture with zero bf16 weights (no pretrained weights), Axolotl DPO,
  LoRA rank 64 on the 7 projections of all 48 layers (336 targets), `paged_adamw_8bit`, gradient
  checkpointing, bf16, `sequence_len` 2048, gradient accumulation 4, DeepSpeed ZeRO-2 with CPU
  optimizer offload, one process on one GPU.
- Bounded smoke settings: 3 optimizer steps on two preference pairs, no checkpoints or reporting,
  SDPA instead of FlashAttention, and the `argilla_chat` template (the original configuration's
  template used the whole chosen conversation as the prompt).
- Bug: `adapter: lora`. Control: `adapter: qlora`. Both keep `load_in_4bit: true`.
- Environment: NVIDIA RTX PRO 4500 Blackwell (32 GiB), Ubuntu, CPython 3.12.15,
  torch 2.9.1+cu130, Accelerate 1.12.0, datasets 4.5.0.

### Measured impact

Without MemSage, 3 launches per variant on an idle GPU, identical numbers within each variant:

| | Bug (`lora`) | Control (`qlora`) |
|---|---|---|
| 4-bit base weights | none: 1,251 plain bf16 parameters | 336 `Params4bit` in 336 bitsandbytes `Linear4bit` |
| frozen weights on CUDA | 29.54 GB (27.51 GiB), 100% of bf16 | 9.72 GB (9.05 GiB), 33% of bf16 |
| peak CUDA allocated | 29,911 MiB | 11,800 MiB |
| peak CUDA reserved | 30,272 MiB | 13,688 MiB |
| last loss | 0.6914 | 0.6931 |

Trainable LoRA weights are 550.5 MB in both. One extra bug launch, while another process held
1.67 GiB of the GPU, ran out of memory (DeepSpeed could not place a 526 MiB buffer with 436.5 MiB
free); it is not counted.

### Limitations

- Three steps with zero weights: the case checks how weights are loaded and what that costs, not
  model quality (zero weights give zero gradients).
- The bug fits on the 32 GiB test GPU; running out of memory is the consequence on smaller GPUs or
  larger batches, not what was measured.
- One process on one GPU with ZeRO-2, one host.

## Part 2: MemSage report

### Verdict

**Reported.** Under `memsage preflight`, the LoRA setup check (E8) compares the quantization the
launch's own configuration requests (`config.yml:4 load_in_4bit: true`) with how the base weights
were actually loaded, and reports `LORA_BASE_QUANT_REQUEST_NOT_APPLIED`: all 336 LoRA target base
weights are plain bf16 (29,540,067,328 bytes). With `adapter: qlora` it sees the same request,
finds 4-bit NF4 base weights and reports no precision finding. The training-intent contract
declares no quantization: the request is read from the configuration, as for a user who believes
it applied.

### How it was run

`memsage preflight --torch` (named `--training` in the October 25 build) with every check, a
training-intent contract (adapter `default`, the 7 LoRA targets, no `base_quantization`), and
MemSage's `TrainerCallback` binding the model Axolotl loaded; then `memsage report --json`. The
October 22 runs used the earlier per-check command form.

| | |
|---|---|
| MemSage | 1.19.3, MemSage build `8f49d549` (2026-10-22); MemSage build `e3390c95` (2026-10-25); later rerun on MemSage build `bb435e6aa` |
| Python | CPython 3.12.15 |
| PyTorch | 2.9.1+cu130 |
| Libraries | Axolotl 0.13.2, Transformers 4.57.6, PEFT 0.18.1, TRL 0.27.0, bitsandbytes 0.49.1, Accelerate 1.12.0, DeepSpeed 0.19.7 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GiB |

### What MemSage reported on the bug

Text report (`adapter: lora`):

```text
preflight: WARN
  [warn] LoRA setup and trainability
      LoRA target findings were observed; base weights not quantized (plain bf16, 27.5 GiB).
        base weights: expected quantized base weights (bnb_fp4, bnb_nf4) (config.yml:4 load_in_4bit: true), found base weights of 336 LoRA targets: 336 plain bf16. If you expected quantized weights, check how your framework applies this setting; declare base_quantization "none" if plain is intended.
```

From the JSON report, for the one bound training process:

```text
LORA_BASE_QUANT_REQUEST_NOT_APPLIED  base weights
  expected: quantized base weights (bnb_fp4, bnb_nf4) (config.yml:4 load_in_4bit: true)
  actual:   base weights of 336 LoRA targets: 336 plain bf16
census: claim not_quantized; plain_bfloat16 14,770,033,664 parameters, 29,540,067,328 bytes
request scan: positive, certain, config.yml:4 load_in_4bit: true
```

### How MemSage points to the problem

The user sees the exact configuration line that asked for 4-bit weights (`config.yml:4
load_in_4bit: true`) next to what was actually loaded: 336 of 336 LoRA target base weights in plain
bf16, 27.5 GiB. That rules out a memory problem elsewhere and tells the user the request was never
applied by the framework. Checking how Axolotl applies `load_in_4bit` leads to its rule that 4-bit
loading needs `adapter: qlora`; changing that one line loads NF4 weights and MemSage then reports
no finding.

### Control

With `adapter: qlora` there is no precision finding. The census is `quantized`: 336 `bnb_nf4`
target weights (13,212,057,600 logical parameters, 6,816,059,712 bytes) plus 243 plain bf16
weights (embeddings, `lm_head`, norms), 9,932,011,840 bytes in all, with the same certain request.

### What the report does and does not say

- It names the configuration line that requested 4-bit, the number of affected targets and the
  bytes actually loaded. It does not say why Axolotl dropped the request (the `adapter: qlora`
  rule); its remedy asks the user to check how the framework applies the setting.
- E8's overall coverage was `measured` on the October 25 build; on the October 22 build it was
  incomplete on the bug and inconclusive on the control (the PEFT version gate of that build), with
  the same census and request scan.
- Monitoring cost no GPU memory: peak allocated 29,910 MiB (bug) and 11,798 MiB (control), equal to
  the runs without MemSage.
- In the later one-launch rerun on MemSage build `bb435e6aa`, E8 still reported the bug and was
  silent on the control, but on the control a separate check (`cycle_held_memory`) warned, and the
  GPU capture was unavailable in both launches. A bug launch with the GPU capture working has not
  been measured.

### Verification record

| Date | MemSage build | Launches | Outcome |
|---|---|---|---|
| 2026-10-22 | `8f49d549` | 3 bug, 3 control | E8 finding 3/3 on the bug; no precision finding 3/3 on the control; numbers identical per variant |
| 2026-10-25 | `e3390c95`, automatic binding | 1 bug, 1 control | E8 warns (coverage measured) on the bug; passes (coverage measured) on the control |
| 2026-11 (results index of 2026-11-22) | `bb435e6aa` | 1 bug, 1 control | E8 finding on the bug, silent on the control; `cycle_held_memory` warned on the control; GPU capture unavailable in both |

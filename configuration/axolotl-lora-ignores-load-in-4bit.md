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

**Reported.** Under `memsage preflight`, the LoRA setup check (E8, "LoRA setup and trainability")
warns on the buggy configuration (`adapter: lora`): it compares the quantization the launch's own
configuration requests (`config.yml:4 load_in_4bit: true`) with how the base weights were actually
loaded and reports `LORA_BASE_QUANT_REQUEST_NOT_APPLIED`: all 336 LoRA target base weights are
plain bf16 (29,540,067,328 bytes). The training-intent contract declares no quantization: the
request is read from the configuration, as for a user who believes it applied.

### How it was run

`memsage preflight --torch` (named `--training` in the October 25 build) with every check, a
training-intent contract (adapter `default`, the 7 LoRA targets, no `base_quantization`), and
MemSage's `TrainerCallback` binding the model Axolotl loaded; then `memsage report` and
`memsage report --json`. The October 22 runs used the earlier per-check command form
(`preflight run --checks E8`, report command `memsage preflight report DIR`).

| | |
|---|---|
| MemSage | 2026-10-22; 2026-10-25; a later rerun |
| Python | CPython 3.12.15 |
| PyTorch | 2.9.1+cu130 |
| Libraries | Axolotl 0.13.2, Transformers 4.57.6, PEFT 0.18.1, TRL 0.27.0, bitsandbytes 0.49.1, Accelerate 1.12.0, DeepSpeed 0.19.7 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GiB |

### memsage run report

Not run for this case.

### memsage preflight report

Two records of the bug launch are kept. The text report is from the 2026-10-22 runs
(`memsage preflight report DIR`, exit 1), as recorded in the case README; the GPU
capture summary that followed it (`UNAVAILABLE`, no deep provider) was not kept.

```text
preflight: WARN
  [warn] LoRA setup and trainability
      LoRA target findings were observed; base weights not quantized (plain bf16, 27.5 GiB).
        base weights: expected quantized base weights (bnb_fp4, bnb_nf4) (config.yml:4 load_in_4bit: true), found base weights of 336 LoRA targets: 336 plain bf16. If you expected quantized weights, check how your framework applies this setting; declare base_quantization "none" if plain is intended.
```

The JSON report is from the 2026-10-25 launch (`memsage preflight
--training`, automatic binding), from `memsage report --json`: the status of every check, then E8
(`lora_targets`) with its finding and the request scan's decision (per-process history and census
rows left out).

```json
{
  "verdict": "warn",
  "checks": [
    {"id": "sequence_truncation", "status": "skip", "coverage_state": "inconclusive", "message": "Truncation was not checked: no comparable observations."},
    {"id": "lora_targets", "status": "warn", "coverage_state": "measured", "message": "LoRA target findings were observed; base weights not quantized (plain bf16, 27.5 GiB)."},
    {"id": "E11_OPTIMIZER_MEMBERSHIP", "status": "skip", "coverage_state": "inconclusive", "message": "Optimizer membership was not checked."},
    {"id": "E9_UPDATE_ELIGIBILITY", "status": "skip", "coverage_state": "inconclusive", "message": "Update eligibility was not checked."},
    {"id": "sharding_redundancy", "status": "skip", "coverage_state": "not_checked", "message": "No sharding claim: the run is not sharded."},
    {"id": "phase_memory", "status": "pass", "coverage_state": "partial", "message": "Phase memory was measured; no comparable regression was established."},
    {"id": "cuda_oom", "status": "pass", "coverage_state": "measured", "message": "No catchable CUDA OOM from bind() until the process exited (uncaught, or in a guard() block). Note: Torch 2.9.1+cu130 is not among B8's tested versions (2.14.1+cu130)."}
  ],
  "lora_targets": {
    "status": "warn",
    "coverage_state": "measured",
    "message": "LoRA target findings were observed; base weights not quantized (plain bf16, 27.5 GiB).",
    "remedy": null,
    "evidence": {
      "outcome": "findings",
      "findings": [
        {
          "actual": "base weights of 336 LoRA targets: 336 plain bf16",
          "adapter": "",
          "census": {
            "base_formats": {
              "plain_bfloat16": {
                "numel": 14770033664,
                "stored_bytes": 29540067328,
                "tensors": 579
              }
            },
            "base_numel": 14770033664,
            "base_stored_bytes": 29540067328,
            "claim": "not_quantized",
            "sample": 0,
            "target_formats": {
              "plain_bfloat16": 336
            },
            "trigger": "bind"
          },
          "code": "LORA_BASE_QUANT_REQUEST_NOT_APPLIED",
          "expected": "quantized base weights (bnb_fp4, bnb_nf4) (config.yml:4 load_in_4bit: true)",
          "first_sample": 0,
          "last_sample": 9,
          "name": "base weights",
          "phase": "train",
          "rank": 0,
          "remedy": "If you expected quantized weights, check how your framework applies this setting; declare base_quantization \"none\" if plain is intended."
        }
      ],
      "decision": {
        "formats": ["bnb_fp4", "bnb_nf4"],
        "keys": {
          "load_in_4bit": "positive",
          "load_in_8bit": "negative"
        },
        "level": "certain",
        "others": 0,
        "source": {
          "key": "load_in_4bit",
          "line": 4,
          "source": "config.yml",
          "value": "true"
        },
        "state": "positive"
      }
    }
  }
}
```

Key lines:

- `[warn] LoRA setup and trainability` / `"lora_targets": "warn"` with coverage `measured`: the only
  check that warns.
- `expected quantized base weights (bnb_fp4, bnb_nf4) (config.yml:4 load_in_4bit: true)`: the
  request, with the file and line it came from (request scan `positive`, level `certain`).
- `found base weights of 336 LoRA targets: 336 plain bf16` and `"stored_bytes": 29540067328`
  (27.5 GiB): what was actually loaded.
- `"code": "LORA_BASE_QUANT_REQUEST_NOT_APPLIED"`: the finding code, in the JSON only.

### memsage preflight report: rerun on main, 2026-12-06

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-06. No control was run. E8 still reports the bug. The GPU capture worked this time; the earlier one-launch rerun had it unavailable. A second warning is new: two NCCL communicators, each with one rank, created for DeepSpeed's single-GPU process groups, hold 776.0 MiB. That is the known [NVIDIA/nccl#2363](https://github.com/NVIDIA/nccl/issues/2363) pattern, not this case's bug. Key lines of the console output:

```text
Saving the dataset (1/1 shards): 100%|██████████| 2/2 [00:03<00:00,  1.68s/ examples]
`torch_dtype` is deprecated! Use `dtype` instead!

Loading checkpoint shards:   0%|          | 0/16 [00:00<?, ?it/s]
      [...]
Loading checkpoint shards:  75%|███████▌  | 12/16 [00:01<00:00,  9.56it/s]
Loading checkpoint shards:  81%|████████▏ | 13/16 [00:01<00:00,  9.05it/s]
Loading checkpoint shards:  88%|████████▊ | 14/16 [00:01<00:00,  8.93it/s]
Loading checkpoint shards: 100%|██████████| 16/16 [00:01<00:00, 10.39it/s]
```

### How MemSage points to the problem

The user sees the exact configuration line that asked for 4-bit weights (`config.yml:4
load_in_4bit: true`) next to what was actually loaded: 336 of 336 LoRA target base weights in plain
bf16, 27.5 GiB. That rules out a memory problem elsewhere and tells the user the request was never
applied by the framework. Checking how Axolotl applies `load_in_4bit` leads to its rule that 4-bit
loading needs `adapter: qlora`; changing that one line loads NF4 weights.

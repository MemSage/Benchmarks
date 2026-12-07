# TRL: `AsyncGRPOTrainer` drops a `torch_dtype` request and loads the model in float32

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | Hugging Face TRL 1.10.0 (`AsyncGRPOTrainer`), transformers 5.15.0, torch 2.11.0+cu130 |
| Upstream report | [huggingface/trl#6684](https://github.com/huggingface/trl/issues/6684) "AsyncGRPOTrainer hardcodes dtype=torch.float32, so a 4B OOMs on an 80 GB card" (2026-08-08, closed) |
| Fix / control | [huggingface/trl#6774](https://github.com/huggingface/trl/pull/6774) "AsyncGRPOConfig : dtype asyncgrpo training" (merged as `fd9e7591`, first released in 1.11.0); the control is TRL 1.11.0 with `model_init_kwargs={"dtype": "bfloat16"}` |
| MemSage status | Reported (the fixed control was not run on the build that reported it) |

### Summary

A user asks TRL's asynchronous GRPO trainer to load a bf16 checkpoint in bfloat16, with
`model_init_kwargs={"torch_dtype": "bfloat16"}`. TRL 1.10.0 drops the request without an error, and
the model trains in float32: twice the weights, twice the optimizer state. Asked for: bfloat16
weights. Got: float32 weights.

### Root cause

`AsyncGRPOTrainer.__init__` in TRL 1.10.0 passes the dtype itself:

```python
model = AutoModelForCausalLM.from_pretrained(
    model,
    device_map=None,
    dtype=torch.float32,
    attn_implementation="kernels-community/flash-attn3",
    **model_init_kwargs,
)
```

A `torch_dtype` key in `model_init_kwargs` is a different keyword, so the call goes through.
Transformers resolves the two as `dtype if dtype is not None else torch_dtype`, so the trainer's
float32 wins. A `dtype` key collides with the explicit argument and raises a `TypeError`, the loud
half of the report. The fix adds `AsyncGRPOConfig.dtype` and passes the request on.

### Reproduction

- A randomly initialized Qwen2 causal LM (6 layers, hidden size 1024, vocabulary 32,000,
  166,231,040 parameters) saved in bfloat16. `AsyncGRPOTrainer` with TRL's own test stubs for the
  rollout worker and the weight transfer (no vLLM server), 3 training steps.
- The bfloat16 request is on the training command (`--dtype bfloat16`), which the workload passes as
  `model_init_kwargs={"torch_dtype": "bfloat16"}`.
- Control: TRL 1.11.0 with the `dtype` key.
- Environment: NVIDIA RTX PRO 4500 Blackwell, CPython 3.12.15, torch 2.11.0+cu130, transformers
  5.15.0. TRL's hard-coded `flash-attn3` kernel has no build for this GPU, so the kernels library
  loads a pinned `flash-attn2` build in its place. The dtype is decided by `from_pretrained` before
  any attention kernel runs.

### Measured impact

Without MemSage, 3 launches per arm, identical within each arm:

| Arm | Model weights | Optimizer state | Allocated after 3 steps | Peak allocated in a step |
|---|---|---|---|---|
| bug: 1.10.0, `torch_dtype` | **float32, 664,924,160 B** | float32, 1,329,848,320 B | **2,020,240,384 B** | 2,689,413,632 B |
| fixed: 1.11.0, `dtype` | bfloat16, 332,462,080 B | bfloat16, 664,924,160 B | 1,016,562,688 B | 1,350,127,104 B |

Allocated memory after training is 1.99 times the control's. Nothing fails and no line says the
request was dropped.

### Limitations

- One small model with random weights, one GPU, three steps. The reported 4B model and its
  out-of-memory error were not reproduced; the oracle is the dtype of the loaded weights.
- No vLLM server: generation, rewards and weight synchronisation are not exercised.
- The bug arm and the control differ in the TRL release and in the `model_init_kwargs` key, because
  `dtype` cannot train on 1.10.0 and `torch_dtype` is dropped on both releases.
- MemSage sees the request because it is on the command line. A script that writes
  `model_init_kwargs` in Python gives MemSage's request scan nothing to read, unless the contract
  declares `base_dtype`.

## Part 2: MemSage report

### Verdict

**Reported.** Under `memsage preflight --torch`, the LoRA check (E8, "LoRA setup and trainability")
warns on the bug that the trainable base Linear weights are 0.5 GiB of float32 on `cuda:0` where the
command asked for bfloat16, and that the model's configuration records float32: the loader itself
used the wider dtype. The fixed control was not run on this build, so false alarms on it were not
checked. Earlier MemSage builds did not report this case: no check compared trainable weights with a
requested dtype, and in a full finetune every weight is trainable.

### How it was run

`memsage preflight --torch --no-auto-bind --contract intent.json --steps 4 --seconds 480` on the workload, which
binds the trainer's model and optimizer itself. The contract is the case's E8 intent (training, no
adapters, base not quantized); it declares no dtype. One launch of the bug, 2026-12-06, through the
case's own harness. Its pass criteria were frozen before this finding's code existed. An amendment,
written after the launch, adds the code and nothing else; with it, the harness scores the launch's
recorded output as detected. The launch was not rerun.

| | |
|---|---|
| MemSage | built from memsage-core `main` at `ae7ecf5c3` (2026-12-06), which includes PR #1348, GPU analysis built in |
| Python | CPython 3.12.15 |
| PyTorch | 2.11.0+cu130 |
| Libraries | TRL 1.10.0, transformers 5.15.0, accelerate 1.15.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### memsage run report

Not run for this case on this build.

### memsage preflight report

Bug (TRL 1.10.0), the end of the launch's output, with the output directory written as `<output>`:

```text
preflight: WARN
  [warn] LoRA setup and trainability
      Base-weight precision findings were observed; base weights not quantized (plain fp32, 0.6 GiB).
        trainable base Linear weights: expected bfloat16 storage (argv:5 dtype: bfloat16), found 0.5 GiB float32 on cuda:0; the model configuration records dtype float32. The model was loaded in a wider dtype than requested: check for a dtype the training code passes to from_pretrained itself, or a request under a key the loader does not read; declare base_dtype if the wider storage is intended.
      Checked over 3 steps (3 microsteps, 8.1 s).
      Not checked: LoRA setup — the contract's LoRA layout is unknown.
  [pass] Requested optimizations that did not run
      torch.optim.adamw.AdamW ran fused: aten::_fused_adamw_ (6 calls). The forward's products ran on bfloat16: aten::mm (72 calls), aten::addmm (54 calls). Checkpointing recomputed in backward: aten::as_strided (468 calls), aten::to (468 calls), aten::copy_ (360 calls), aten::view (360 calls).
      Checked over 3 steps (3 microsteps, 8.1 s).
      Not checked: requested optimizations — the requested attention implementation has no adapter, so which backend ran is unknown.
      note: torch 2.11.0+cu130 was observed, but the check was tested with torch 2.14.
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 3 (rank 0): libcublas.so.13 16.3 MiB.
      Where it was allocated:
        libcublas.so.13 8.1 MiB in 3 allocations (no symbols) [from qwen2/modeling_qwen2.py:97 in Qwen2RotaryEmbedding.forward]
        libcublas.so.13 8.1 MiB in 3 allocations (no symbols) [from trainer/utils.py:1400 in _ChunkedLogProbFunction.backward]
      Checked over 3 steps (3 microsteps, 8.1 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 3 steps (3 microsteps, 8.1 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (3 in all, 0.33 s per process); those steps ran with this memory freed
preflight advisory reports: <output>
```

Key lines:

- `trainable base Linear weights: expected bfloat16 storage (argv:5 dtype: bfloat16), found 0.5 GiB
  float32 on cuda:0`: E8's finding `BASE_DTYPE_LOADED_WIDER_THAN_REQUESTED`. `argv:5` points at
  the `--dtype bfloat16` argument of the training command. The 0.5 GiB are the base Linear weights; the
  embeddings and norms are not compared.
- `the model configuration records dtype float32`: Transformers writes the dtype it loaded with to
  `config.dtype`. MemSage reads it when the model is bound, so it can tell a loader that ignored the
  request from a wrapper that upcast the weights later (for example Accelerate's FSDP2 upcast),
  which it is designed not to report (not measured in this case).
- `Not checked: LoRA setup`: this is a full finetune without adapters, so the LoRA part of E8 has
  nothing to check; the base-precision comparison ran.

### How MemSage points to the problem

The command asked for bfloat16, and MemSage reports that the trained weights are float32 and that
the loader itself chose float32. Its advice, "check for a dtype the training code passes to
from_pretrained itself, or a request under a key the loader does not read", leads to both halves of
the bug: `AsyncGRPOTrainer` passes `dtype=torch.float32` to `from_pretrained`, and the user's
`torch_dtype` key is the one Transformers then ignores.

# DeepSpeed ZeRO-3: `linear.py` keeps every gathered weight in a module-global dict

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | DeepSpeed 0.18.2 (PyPI sdist) with a buggy `deepspeed/runtime/zero/linear.py` laid over it; PEFT 0.21.0 (LoRA with DoRA), transformers 5.17.0, accelerate 1.11.0, GPT-2 |
| Upstream report | No public issue. The buggy file is an earlier form of DeepSpeed's ZeRO-3 `linear.py`, taken from a private case study |
| Fix / control | Stock DeepSpeed 0.18.2 `linear.py`, which saves the tensors with `ctx.save_for_backward` |
| MemSage status | Reported |

### Summary

ZeRO-3 gathers a layer's full weights onto the GPU only while the layer runs. The buggy `linear.py`
stores every `weight` and `bias` passed to `LinearFunctionForZeroStage3.forward` in a module-global
dict, `tensor_map`, and never removes them. CUDA memory grows by about 82 MiB per optimizer step until
the run is out of memory; training gives no error until then. In the reproduction, allocated memory
grew by about 4,553 MiB between steps 5 and 60, while the stock file stayed flat.

### Root cause

In the buggy `deepspeed/runtime/zero/linear.py`:

```python
tensor_map = {}
...
ctx.save_for_backward(input, torch.tensor(weight_id), torch.tensor(bias_id))
tensor_map[weight_id] = weight   # never removed
tensor_map[bias_id] = bias
...
weight = tensor_map[weight_id.item()]   # backward looks the tensors up again
```

Stock 0.18.2 saves `input, weight, bias` with `ctx.save_for_backward` and reads them back from
`ctx.saved_tensors`, so autograd releases them after backward.

### Reproduction

- GPT-2 (`openai-community/gpt2`, revision `607a30d7`), `LoraConfig(r=8, lora_alpha=32,
  lora_dropout=0.1, use_dora=True)`, DeepSpeed ZeRO-3 with parameter and optimizer offload to CPU,
  fp16. One process on one GPU, 60 optimizer steps on random tokens of length `n_positions`, seed 42.
- Bug: the buggy `linear.py` copied over a stock DeepSpeed 0.18.2 install. Control: the stock file.
- Deviations from the original study: one process instead of two; 60 steps on random tokens instead
  of 10 epochs of wikitext. DoRA is part of the trigger.
- Hardware and runtime (reproduction, 2026-10-19): NVIDIA RTX PRO 4500 Blackwell, CPython 3.12.15,
  torch 2.9.1+cu130. The MemSage runs used CPython 3.12.8 and torch 2.9.1+cu128.

### Measured impact

Without MemSage, three 60-step launches per variant (2026-10-19):

| Variant | CUDA allocated, step 5 to 60 | Per step | `tensor_map` entries | Peak reserved |
|---|---|---|---|---|
| Bug | +4,552.6 / +4,552.6 / +4,555.3 MiB | 81-86 MiB | +12 per step, 38 to 746 | about 7.0 GB |
| Stock (control) | 0.0 / 0.0 / 0.0 MiB | 0 | absent | about 1.6 GB |

Losses match between variants (11.702 and 11.701): the leak does not change the computation. Run
longer (600 steps) under MemSage, the bug ends in a CUDA out-of-memory error at about step 314.

### Limitations

- The buggy file is laid over a current DeepSpeed release, not taken from a DeepSpeed version that
  shipped it; there is no public upstream history for it.
- One process on one GPU; random tokens.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported persistent CUDA growth of 82.2 MiB per step and named
its holder, `deepspeed.runtime.zero.linear.tensor_map[<int>]`. `memsage preflight --torch` reported a
`POTENTIAL LEAK` of the same 82.2 MiB per step, with the holders `tensor_map[<int>]` and
`tensor_map[<int>].grad`. Both name the module-global dict that the fix removes.

### How it was run

One run of the bug per mode, 2026-11-25.

| | `run --torch` | `preflight --torch` |
|---|---|---|
| MemSage build | `d4180002` | a MemSage development build of 2026-11-25 |
| Python | CPython 3.12.8 | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 | 2.9.1+cu128 |
| Libraries | DeepSpeed 0.18.2 (buggy `linear.py`), PEFT 0.21.0, transformers 5.17.0, accelerate 1.11.0 | same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

### What MemSage reported on the bug

- `run --torch` (`d4180002`): CUDA allocated bytes grew 82.2 MiB per step over steps 3-7, before the
  out-of-memory error, held by `deepspeed.runtime.zero.linear.tensor_map[<int>]`.
- `preflight --torch`: `POTENTIAL LEAK`, CUDA allocated bytes grew 82.2 MiB per step at
  `runtime/zero/partition_parameters.py:68`; holders `tensor_map[<int>]` and
  `tensor_map[<int>].grad`.
- Earlier, on 2026-11-13 (`run --torch`, six bug runs on a build of that date), the CUDA growth
  holders named `tensor_map[<int>]` and its `.grad`, with the tensors added at `linear.py:64` in
  `LinearFunctionForZeroStage3.forward` (24 of 24 located insertions). The host-leak section of the
  same reports said `NO LEAK DETECTED` or `LEAK CHECK INCONCLUSIVE`; the finding is in the CUDA
  section.

### How MemSage points to the problem

The report shows CUDA memory growing by the same 82.2 MiB every step and names the object holding
it: the module-global dict `deepspeed.runtime.zero.linear.tensor_map`, keyed by integer, with the
weights and their `.grad` as values. A global dict that gains entries every step and is never
cleared is the root cause, and opening `linear.py` shows the entries are only needed to find the
tensors again in backward. The fix follows directly: keep the tensors with `ctx.save_for_backward`,
as stock DeepSpeed does, so autograd frees them after backward.

### Control

The stock-`linear.py` control was not rerun on the 2026-11-25 builds. On 2026-11-13 (`run --torch`,
six runs on a build of that date) it was `NO SUSTAINED GROWTH` every time.

### What the report does and does not say

- It names the holder, the module-global `tensor_map`, which is the defect.
- The `preflight` allocation site, `partition_parameters.py:68`, is in DeepSpeed's parameter
  partitioning code, not the line that stores the tensor in `tensor_map`; the holder carries that.
- It does not say how to fix it (save the tensors for backward instead).

### Verification record

| Date | Build | Run | Outcome |
|---|---|---|---|
| 2026-10-19 | none | bug x3, stock x3, 60 steps | 3/3 reproduced, 3/3 flat |
| 2026-11-13 | build of that date | `run --torch`, bug x6, stock x6 | bug: holder `tensor_map`; stock: `NO SUSTAINED GROWTH` 6/6 |
| 2026-11-25 | `d4180002` | `run --torch`, bug x1 | 82.2 MiB/step, holder `tensor_map[<int>]` |
| 2026-11-25 | development build | `preflight --torch`, bug x1 | `POTENTIAL LEAK`, 82.2 MiB/step, holder `tensor_map` |

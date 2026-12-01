# verl: collected micro-batch outputs keep the autograd graph

[← gpu-dead-references](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU memory held by dead references |
| Application | verl at `bb3d9b43` (the fix's first parent), FSDP engine (`verl/workers/engine/fsdp/transformer_impl.py`), with transformers 4.56.1 and peft 0.17.1 |
| Upstream report | [verl-project/verl#6698](https://github.com/verl-project/verl/issues/6698), fixed by [PR #6699](https://github.com/verl-project/verl/pull/6699) (`dbbf0853`, merged 2026-06-12; in v0.9.0, not in v0.8.0) |
| Fix / control | The same tree with PR #6699's change: the collected outputs are detached |
| MemSage status | Reported |

### Summary

verl's FSDP engine runs one actor update as many micro-batches and keeps every micro-batch's output
until the batch ends. At the buggy commit those outputs' `log_probs` are still attached to autograd,
so each one keeps its graph alive. With LoRA and activation checkpointing each graph keeps the embedding
output and a same-size buffer from backward: +256 MiB per micro-batch in the reproduction, a step-3
peak of 5,714.0 MiB against 4,946.0 MiB with the fix (4 micro-batches). The issue reports about
0.27 GiB per micro-batch, from 24.8 to 64 GiB and then out of memory, and 16.2 GiB flat after the fix.

### Root cause

```python
# verl/workers/engine/fsdp/transformer_impl.py at bb3d9b43 (abridged)
for micro_batch in micro_batches:
    loss, meta_info = self.forward_step(...)   # meta_info["model_output"]["log_probs"].grad_fn is set
    loss.backward()
    output_lst.append(meta_info)
return postprocess_batch_func(output_lst=output_lst, ...)
```

The values in `output_lst` are read again; the graph behind them is not. With LoRA the embedding output
requires grad, so each retained graph holds two `[tokens, hidden]` bf16 tensors. They are freed only
when the batch's outputs are, so the memory is bounded by the batch. Unlike a plain dead variable, the
name is still used, so the remedy is `detach()`, not `del`.

### Reproduction

- verl's own `FSDPEngineWithLMHead.train_batch` (FSDP2, world size 1, `sft_loss`) on a random-weight
  Qwen3: 2 layers, hidden 4096, LoRA r=8 on all linear layers, verl's default non-reentrant
  checkpointing. Each batch is 4 micro-batches of 16,384 tokens (the issue's hidden size and maximum
  packed length).
- Bug: verl at `bb3d9b43`. Control: the same tree with PR #6699's change, which reproduces the fix
  commit's file.
- Deviations: 2 layers and an 8,192-token vocabulary instead of Qwen3-8B; 4 micro-batches instead of
  about 400; SFT instead of GRPO loss; SDPA instead of flash attention; one process; torch 2.9.1
  instead of 2.8.0.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.9.1+cu128, transformers 4.56.1,
  peft 0.17.1, CPython 3.12.8.

### Measured impact

Measured without MemSage; 3 launches per arm with identical memory readings (losses differ slightly
after step 1).

| | Bug | Control (PR #6699) |
|---|---|---|
| Allocated before micro-batches 1-4, step 3 | 541.8, 801.4, 1,057.4, 1,313.5 MiB | 541.8, 801.4, 801.4, 801.5 MiB |
| Peak, step 3 | 5,714.0 MiB | 4,946.0 MiB |

Each micro-batch after the second adds 256 MiB in the bug and nothing with the fix; the peaks differ by
3 x 256 = 768 MiB. The 259.6 MiB rise before micro-batch 2 is on both arms (read from the code as the
loop's own `loss` keeping the previous graph; not tested) and is not counted as the bug.

### Limitations

- A 2-layer model with 4 micro-batches, one process, one host; the issue's scale (about 400
  micro-batches on Qwen3-8B) is not run.
- SFT loss and SDPA instead of the issue's GRPO and flash attention.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch`'s late-release check (B16) warns that 768.0 MiB in six
128.0 MiB storages, last used in backward, stayed allocated across step 2's peak; that is exactly the
retained memory. On the fixed control it reports no such storages. A MemSage development build of
2026-11-25 also names what holds them: the autograd graph of
`output_lst[i]['model_output']['log_probs']` in `FSDPEngine.forward_backward_batch`. Earlier builds
reported the same 768.0 MiB with "holder unknown".

### How it was run

`memsage preflight --torch --steps 3`, one launch per arm on 2026-11-23; the bug arm again on
2026-11-25, on two later development builds.

| | |
|---|---|
| MemSage build | `f6c62773` (2026-11-23, both arms); `c9234680` (2026-11-25, bug); a 2026-11-25 development build that adds holder naming (bug) |
| Python | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 |
| Libraries | transformers 4.56.1; peft 0.17.1; verl `bb3d9b43` and the fixed tree |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### What MemSage reported on the bug

| Check | Bug |
|---|---|
| B16 late release | **warn**: 768.0 MiB stayed allocated across the peak of step 2: three storages allocated at `modeling_qwen3.py:371` (the embedding) and three by `aten::_to_copy`, 128.0 MiB each, last used in backward |
| Holder | "holder unknown" at `f6c62773` and `c9234680`; with the 2026-11-25 holder-naming build, the autograd graph of `output_lst[i]['model_output']['log_probs']` in `FSDPEngine.forward_backward_batch` |
| B14 dead references | warn, on other memory: `query_states`, `key_states`, `value_states` (384 MiB) in transformers' `Qwen3Attention.forward`, plus `batch_num_tokens` and `loss` (8 and 4 bytes) in `forward_backward_batch`, the same on both arms |

### How MemSage points to the problem

The late-release warning tells the user that 768 MiB in six equal storages, made by the embedding and a
copy and last used in backward, is still allocated at the next step's peak, which is the signature of
retained autograd graphs. With holder naming, the report names the path that keeps them:
`output_lst[i]['model_output']['log_probs']` in `forward_backward_batch`. Since the values are read but
their graph is not, the user is led to detach the collected outputs, which is upstream's fix
(PR #6699).

### Control

- B16: pass, no storages.
- B14: the same warning as on the bug (transformers attention locals and two tiny locals), which is not
  this bug.

### What the report does and does not say

- B16 reports exactly the retained bytes on the bug and nothing on the control.
- The dead-reference check (B14) does not name `output_lst`, as expected: the list is read again after
  the loop, so no name is dead; only the graph behind its values is unused.
- Before the holder-naming build, which line holds the graph came from reading the code and the
  control, not from MemSage.
- B16 ignores storages under 64 MiB: a first attempt with 32 MiB storages (hidden 2048, 8,192 tokens)
  was not reported.
- One `preflight` launch per arm per build.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-23 | none | bug and control without MemSage, 3 each | reproduced: +256 MiB per micro-batch on the bug, none on the control; identical memory readings |
| 2026-11-23 | `f6c62773` | `preflight --torch --steps 3`, 1 per arm | bug: B16 warns, 768.0 MiB, holder unknown; control: B16 pass |
| 2026-11-25 | `c9234680` | `preflight --torch`, bug x1 | the same 768.0 MiB, holder unknown |
| 2026-11-25 | development build with holder naming | `preflight --torch`, bug | the same memory, holder named: `output_lst[i]['model_output']['log_probs']` |

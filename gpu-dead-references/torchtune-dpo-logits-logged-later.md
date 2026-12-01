# torchtune DPO: the recipe keeps its policy logits for logging only

[← gpu-dead-references](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU memory held by dead references |
| Application | torchtune at `898670f0` (the parent of #1243's merge), `recipes/lora_dpo_single_device.py` |
| Upstream report | [pytorch/torchtune#1243](https://github.com/pytorch/torchtune/pull/1243), merged 2024-07-30 as `0fbc991f`, fixed; follows [#1046](https://github.com/pytorch/torchtune/pull/1046) and [#1235](https://github.com/pytorch/torchtune/pull/1235) |
| Fix / control | The recipe at #1243: take the logits' means right after the policy forward, then `del` the two locals |
| MemSage status | Reported |

### Summary

torchtune's single-device LoRA DPO recipe keeps `policy_chosen_logits` and `policy_rejected_logits`
(two views of one logits storage) only to log their means after backward and the optimizer step. They
are live until that logging point, and dead from there until the next step's policy forward rebinds
them. In the reproduction the peak is 3,576.1 MiB against 3,076.1 MiB with #1243, and the bug keeps
500.0 MiB more between steps. The memory is bounded (one batch's logits), not growing. A second dead
reference, `_` holding the previous step's reference logits, is left in place by #1243.

### Root cause

```python
(
    policy_chosen_log_probs,
    policy_rejected_log_probs,
    policy_chosen_logits,
    policy_rejected_logits,
) = self.concatenated_forward(self._model, batch)
with torch.no_grad(), disable_adapter(self._model):
    (reference_chosen_log_probs, reference_rejected_log_probs, _, _) = self.concatenated_forward(self._model, batch)
...
loss.backward()
...
    if self.global_step % self._log_every_n_steps == 0:
        log_dict = {
            ...
            "logits/rejected": policy_rejected_logits.detach().mean().cpu(),
            "logits/chosen": policy_chosen_logits.detach().mean().cpu(),
        }
```

Autograd does not need the logits (`log_softmax` saves its output). The two locals keep the
524,288,000 B storage alive through the reference forward, the loss and backward (live: a later line
reads them), and then, after the logging point, through the next policy forward (dead: nothing reads
them before they are rebound). #1243 moves the read earlier and deletes the names.

### Reproduction

- `LoRADPORecipeSingleDevice.train()` at `898670f0` (bug) and at `0fbc991f` (control), unchanged apart
  from indentation, with the recipe's own `concatenated_forward`, `get_batch_log_probs`, `LoRALinear`,
  `disable_adapter` and `DPOLoss` from the same commit.
- Model: transformers' `LlamaForCausalLM` from a config (vocabulary 32,000, hidden 1024, 8 layers,
  16 heads, intermediate 2752, random weights, bf16), LoRA rank 8 on `q_proj` and `v_proj`, activation
  checkpointing on. 9 batches of 8 x 1024 random tokens; `DPOLoss` beta 0.1; AdamW at lr 5e-4.
- Deviations: an HF Llama of about 167 M parameters instead of `lora_llama2_7b`; bf16 logits instead of
  upstream's fp32 (upstream's storage is twice this size, the lifetimes are the same); random tokens;
  gradient accumulation 1 and `log_every_n_steps: 2` instead of 16 and 1; current torch and
  transformers; torchtune itself not installed.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, transformers
  5.22.2, Triton 3.8.0, CPython 3.12.15.

### Measured impact

Measured without MemSage; identical bytes in every launch (3 per variant).

| | Bug | Control (#1243) |
|---|---|---|
| Peak allocated | 3,749,804,032 B (3,576.1 MiB) | 3,225,517,056 B (3,076.1 MiB) |
| Peak requested, first reached | 3,748,263,986 B, step 2, reference forward | 3,223,975,990 B, step 2, reference forward |
| Requested high-water during step 2's policy forward | 3,224,414,330 B | 2,700,126,334 B |
| Allocated at the end of every step | 1,484,298,240 B | 960,011,264 B |

The peak difference is 524,286,976 B (500.0 MiB), the policy logits storage. The control's
between-step memory still includes the reference logits held by `_`.

### Limitations

- One model shape, one sequence length, one host, one torch version; bf16 logits.
- Only the recipe's loop and helpers are upstream code; the accumulation and logging intervals differ
  from the config.
- The `_` dead reference is inferred from the code and the site bytes; its saving was not measured.
- The logged DPO loss is not bitwise reproducible across launches; the memory is.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` names `policy_chosen_logits` (500.0 MiB) and `_` (500.0 MiB,
the previous step's reference logits) as dead references held through step 2's forward. On the #1243
control the policy logits are no longer reported; it still names `_`, a dead reference the upstream fix
leaves in place, and four 16.0 MiB locals inside transformers. `memsage run --torch` measures both peaks
exactly in step 2's forward (3,576.1 against 3,076.1 MiB); by design it does not judge whether a
reference is dead.

### How it was run

`memsage preflight --torch` and `memsage run --torch`, 2026-11-22, one launch per variant and mode,
except that the bug's first `run` launch lost its capture (an intermittent MemSage issue) and was rerun
3 times. Earlier `run --torch` verifications: 2026-11-11 (3 per variant) and 2026-11-14 (bug, 1).

| | |
|---|---|
| MemSage build | `504d6cfb` (1.0.0, a MemSage development build); `3ec0e62e` on 2026-11-11; `11ecb644a` on 2026-11-14 |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0; transformers 5.22.2; torchtune `898670f0` and `0fbc991f` (recipe lines only) |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### What MemSage reported on the bug

`preflight --torch` (dead-reference check, B14): `policy_chosen_logits` (500.0 MiB), plus `_`
(500.0 MiB, the previous step's reference logits), held through step 2's forward.

`run --torch`: exact peak 3,576.1 MiB in step 2's forward, all three 2026-11-22 reruns; no growth
finding. The `cuda:0 peak by phase` row and sites from the 2026-11-11 report:

```text
  cuda:0 peak by phase  3,748,263,986 B  tracked requested bytes; step 2 in forward; steady 3,574.6 MiB in forward
                                         (steps 2-3), 0 MiB; startup 3,009.4 MiB in backward; peak moved 1 times,
                                         last backward -> forward at step 2
    ACTIVATION          2,281,295,866 B  61% of the peak
    TEMPORARY           1,047,756,728 B  28% of the peak
    PARAMETER             334,006,272 B   9% of the peak
    call site           1,572,864,000 B  Linear.forward:134 (torch) <- LlamaForCausalLM.forward:468 <- ...; ACTIVATION; 42%
    call site           1,047,552,000 B  Recipe.get_batch_log_probs:201 <- Recipe.concatenated_forward:169; TEMPORARY; 28%
    call site             523,776,000 B  Recipe.get_batch_log_probs:201 <- Recipe.concatenated_forward:169; ACTIVATION; 14%
```

The lm_head site holds three logits storages at the bug's peak (two at the control's), but run mode
does not split it by holder.

### How MemSage points to the problem

The `preflight` warning names `policy_chosen_logits` (500.0 MiB) as held, unread, through the next
step's forward. A user who looks for the variable's last read finds the logging block after the
optimizer step, which is the cause; upstream's fix (#1243) moves that read up and deletes the names.
The same warning also names `_`, the previous reference logits, which points to a second dead reference
in the same loop that the upstream fix leaves in place.

### Control

- `preflight --torch`: `policy_chosen_logits` no longer appears. Still reported, in step 3's forward at
  1,688.2 MiB, below that forward's peak: `_` (500.0 MiB), and `query_states`, `key_states`,
  `value_states` in `LlamaAttention.forward` and `inputs_embeds` in `LlamaModel.forward` (16.0 MiB
  each).
- `run --torch`: exact peak, 3,076.1 MiB, in step 2's forward.

### What the report does and does not say

- `preflight` separates the fixed bug (the policy logits) from the remaining one (`_`), which the case
  infers from the code but does not measure.
- The control is not finding-free: `_` and the four transformers locals are reported there.
- In `run` mode the extra storage shows only as a larger lm_head site.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-11 | `3ec0e62e` | bug and control without MemSage, 3 each | 6/6 reproduced, identical bytes |
| 2026-11-11 | `3ec0e62e` | `run --torch`, 3 per variant | exact peak in forward 3/3 each, all 8 steps captured |
| 2026-11-14 | `11ecb644a` | `run --torch`, bug x1 | exact peak, step 2, forward |
| 2026-11-22 | `504d6cfb` | `run --torch`: bug x4 (first capture lost, then 3 reruns), control x1 | exact peaks, 3,576.1 MiB (3/3) and 3,076.1 MiB |
| 2026-11-22 | `504d6cfb` | `preflight --torch`, 1 per variant | bug: policy logits and `_` named; control: `_` and four 16 MiB locals |

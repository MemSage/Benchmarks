# torchtune: the training loop keeps its dead `logits` through backward

[← gpu-dead-references](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU memory held by dead references |
| Application | torchtune at `f0a15c55` (the parent of #1235), `recipes/full_finetune_single_device.py` |
| Upstream report | [pytorch/torchtune#1046](https://github.com/pytorch/torchtune/pull/1046) (merged 2024-06-04, LoRA distributed recipe) and [#1235](https://github.com/pytorch/torchtune/pull/1235) (merged 2024-07-28 as `8a98fbaa`), fixed |
| Fix / control | #1235's `del logits` right after the loss |
| MemSage status | Reported |

### Summary

torchtune's single-device full fine-tuning recipe never reads `logits` after computing the loss, but
the local still owns the fp32 (batch, seq - 1, vocab) tensor through `loss.backward()` and the
optimizer step. In the reproduction that is 500 MiB on top of the backward peak: 3,497.4 MiB against
2,997.4 MiB with the upstream `del logits`. The memory is bounded (one batch's logits), not growing.
A comment on #1235 reports "13GB less for 24k sequence len with QLoRA, bsz=1".

### Root cause

```python
logits = self._model(tokens, mask=mask, input_pos=input_pos)
logits = logits[..., :-1, :].contiguous()
labels = labels[..., 1:].contiguous()
logits = logits.transpose(1, 2)
loss = self._loss_fn(logits, labels)
...
loss.backward()
```

`CrossEntropyLoss` saves `log_softmax`'s output, not its input, so autograd does not need the logits.
Only the local keeps them, until the next batch's forward rebinds `logits`. Here that is
524,032,000 B (2 x 2047 x 32000 x 4).

### Reproduction

- The loop lines of `FullFinetuneRecipeSingleDevice.train()` at `f0a15c55`, run unchanged apart from
  indentation; the control adds #1235's lines (the patched file equals `8a98fbaa`'s byte for byte).
- Model: transformers' `LlamaForCausalLM` from a config (vocabulary 32,000, hidden 1024, 4 layers,
  8 heads, intermediate 2752, untied output, random weights, bf16, 221.5 MiB of parameters); a wrapper
  returns `.logits.float()`, as torchtune's decoder does.
- 8 batches of 2 x 2048 random tokens, `CrossEntropyLoss`, `torch.optim.AdamW` at lr 2e-5.
- Deviations: an HF Llama of about 116 M parameters instead of `llama2_7b`; random tokens instead of
  Alpaca; `AdamW` instead of `PagedAdamW`; current torch and transformers; torchtune itself is not
  installed (only the loop's own lines run, so variable lifetimes are upstream's).
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, transformers
  5.22.2, Triton 3.8.0, CPython 3.12.15.

### Measured impact

Measured without MemSage; identical in every launch (3 per variant).

| | Bug | Control (#1235) |
|---|---|---|
| Peak allocated | 3,667,276,288 B (3,497.4 MiB) | 3,142,988,288 B (2,997.4 MiB) |
| Peak requested, first reached | 3,658,774,876 B, step 2, backward | 3,134,742,876 B, step 2, backward |
| Peak reserved | 4,068,474,880 B | 3,544,186,880 B |
| Allocated after the run | 764,599,296 B | 764,599,296 B |

The difference is 524,288,000 B (500.0 MiB): the dead logits rounded up to the allocator's block.

### Limitations

- One model shape, one sequence length, one host, one torch version. The saving scales with
  batch x sequence x vocabulary; the 13 GB reported upstream came from a 24k sequence.
- Only the loop is upstream code; the model, data and optimizer are stand-ins.
- The losses differ slightly from step 2 on although the `del` changes nothing computed; the cause was
  not established.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` names the dead `logits` (499.8 MiB) in the recipe's training
loop, held through backward of step 2 at the step's peak, with the fix `del`. On the control (#1235)
it makes no claim. `memsage run --torch` measures both peaks exactly in backward (3,497.4 against
2,997.4 MiB) and lists the `.contiguous()` line that creates the logits as the bug's largest call site;
by design it does not judge whether a reference is dead.

### How it was run

`memsage preflight --torch` and `memsage run --torch`, 2026-11-22: one launch per variant and mode,
except the `preflight` control, which was rerun until its dead-reference check ran (three launches;
36 inspections). Earlier `run --torch` verifications: 2026-11-11 (3 per variant) and 2026-11-14 (bug, 1).

| | |
|---|---|
| MemSage build | `504d6cfb` (1.0.0, a MemSage development build); the rerun `preflight` control on `dccc8993` (the same with a clearer error message for a refused capture start); `3ec0e62e` on 2026-11-11; `11ecb644a` on 2026-11-14 |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0; transformers 5.22.2; torchtune `f0a15c55` (loop lines only) |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### What MemSage reported on the bug

`preflight --torch` (dead-reference check, B14): `logits` (499.8 MiB) in the recipe's training loop,
held through backward of step 2 at the step's peak; fix: `del`.

`run --torch`, rendered GPU section (2026-11-11 verification; the 2026-11-22 run gave the same peak):

```text
  GPU peak        3,497.4 MiB       highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  cuda:0 peak by phase
                  3,489.3 MiB       tracked requested bytes; step 2 in backward; steady 3,489.3 MiB in backward (steps
                                    2-3), 0 MiB; startup 3,014.2 MiB in backward; usage layer unavailable (baseline not
                                    yet active)
    ACTIVATION    1,793.2 MiB       51% of the peak
    INTERMEDIATE  999.5 MiB         29% of the peak
    OPTIMIZER_STATE
                  443.0 MiB         13% of the peak
    PARAMETER     221.5 MiB         6% of the peak
    call site     499.8 MiB         Recipe.train_bug:133 <- run:233 <- run:71; ACTIVATION; 14% of the peak; from B's
                                    peak, built from step 2
    call site     499.8 MiB         cross_entropy:3561 (torch) <- Recipe.train_bug:137 <- run:233 <- run:71; ACTIVATION;
                                    14% of the peak
```

`Recipe.train_bug:133` is the `.contiguous()` line that creates the dead `logits`. Badge:
`NO SUSTAINED GROWTH`, no finding.

### How MemSage points to the problem

The `preflight` warning says that `logits` (499.8 MiB) in the recipe's training loop is held only by a
variable the code never reads again, through backward and at the step's peak. A user reading the loop
finds that `logits` is last used to compute the loss, and the warning's remedy, `del`, is exactly the
line upstream added in #1235. In `run` mode the same tensor appears as the largest call site, the
`.contiguous()` line that creates it.

### Control

- `preflight --torch`: the dead-reference check ran and made no claim.
- `run --torch`: exact peak, 2,997.4 MiB, in backward; no site for the dead logits (its largest is
  `cross_entropy:3561 (torch) <- Recipe.train_fixed:196`, 499.8 MiB).

### What the report does and does not say

- `preflight` names the variable, its size, that it is held at the step's peak, and the remedy.
- `run` labels the dead tensor `ACTIVATION` although autograd saved nothing from it; with only the bug's
  run report, a user sees a 500 MiB "activation" next to the loss's own tensors.
- The control's `preflight` check needed three launches before it ran.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-11 | `3ec0e62e` | bug and control without MemSage, 3 each | 6/6 reproduced, identical bytes |
| 2026-11-11 | `3ec0e62e` | `run --torch`, 3 per variant | exact peak in backward 3/3 each, all 8 steps captured |
| 2026-11-14 | `11ecb644a` | `run --torch`, bug x1 | exact peak, step 2, backward |
| 2026-11-22 | `504d6cfb` | `run --torch`, 1 per variant | exact peaks, 3,497.4 and 2,997.4 MiB |
| 2026-11-22 | `504d6cfb` / `dccc8993` | `preflight --torch`: bug x1, control x3 | bug: `logits` named; control: no finding once the check ran |

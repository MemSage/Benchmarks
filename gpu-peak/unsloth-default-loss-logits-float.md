# Unsloth: Qwen3.5 keeps the stock loss, whose `logits.float()` doubles the training peak

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | unsloth 2026.5.2, unsloth_zoo 2026.5.1, transformers 5.5.0, peft 0.21.2, trl 0.24.0, PyTorch 2.10.0+cu130 |
| Upstream report | [unslothai/unsloth#5441](https://github.com/unslothai/unsloth/issues/5441), closed |
| Fix / control | Fixed by [unslothai/unsloth-zoo#656](https://github.com/unslothai/unsloth-zoo/pull/656) (`b6d292bb`, merged 2026-05-17, released in unsloth_zoo 2026.5.2). The control applies that PR's sweep in-process to unsloth_zoo 2026.5.1 |
| MemSage status | Reported |

### Summary

Unsloth loads Qwen3.5 as `Qwen3_5ForConditionalGeneration`, whose loss type is not the one Unsloth
patches, so the model trains with transformers' stock `ForCausalLMLoss`. That loss runs
`logits.float()` and materializes the full (sequence x vocabulary) logits in fp32, plus fp32
cross-entropy intermediates and the fp32 logits gradient. In the reproduction the training peak is
15,896 MiB against 7,059 MiB with the fix (ratio 2.25). The training state between steps and the loss
are the same in both.

### Root cause

`FastLanguageModel` loads Qwen3.5 models as `Qwen3_5ForConditionalGeneration`, whose `loss_type` is
`"ForConditionalGeneration"`. unsloth_zoo 2026.5.1's `patch_loss_functions()` replaces only
`LOSS_MAPPING["ForCausalLM"]`, so `model.loss_function` stays the stock `ForCausalLMLoss`, which casts
the whole logits tensor with `logits.float()` before cross-entropy. For 4,096 tokens and a 248,320-token vocabulary that tensor alone is 4,068,474,880 B. unsloth-zoo#656
patches every `LOSS_MAPPING` key still aliased to the stock loss.

### Reproduction

- A random-weight Qwen3.5 (4 text layers in the original 3 linear-attention + 1 full-attention
  pattern, a 1-block vision tower; vocabulary 248,320 and hidden 2,560 unchanged), loaded with
  `FastLanguageModel.from_pretrained` in bf16, LoRA r=16 on every projection with Unsloth's gradient
  checkpointing, `torch.optim.AdamW(lr=1e-4)`, 8 steps on one 4,096-token sequence.
- Bug: the stock `ForCausalLMLoss`, as unsloth_zoo 2026.5.1 leaves it. Control:
  `UnslothForCausalLMLoss` from #656's sweep applied in-process. The released 2026.5.2, checked once
  without MemSage, gave a requested-bytes peak byte-identical to the in-process control.
- Deviations: a cut-down model; sequence 4,096 instead of 8,192 (an 8,192-token bug run peaked at
  31,033,726,976 B, the OOM the report sees on 24 GB); linear attention runs the torch fallback.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB); torch 2.10.0+cu130, Triton 3.6.0,
  CPython 3.12.15 and the library versions above.

### Measured impact

Measured without MemSage; identical peak bytes in every launch (3 per variant).

| | Bug (stock loss) | Control (#656 sweep) |
|---|---|---|
| Peak allocated | 16,668,022,784 B (15,895.9 MiB) | 7,402,258,432 B (7,059.3 MiB) |
| Peak reserved | 18,463,326,208 B (17,608.0 MiB) | 7,751,073,792 B (7,392.0 MiB) |
| Allocated between steps 2-8 | 4,420,627,968 B | 4,420,627,968 B |
| Loss after 8 steps | 12.8742 | 12.8740 |

The difference, 9,265,764,352 B (8,836.5 MiB), is 2.28 times the fp32 logits tensor.

### Limitations

- A cut-down random-weight model at half the report's sequence length, one host, torch 2.10.0.
- The control is the fix applied in-process to unsloth_zoo 2026.5.1, not the released 2026.5.2.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` measured the exact peak, 15,895.9 MiB, placed it in backward, and
named its three largest sites, 3,880.0 MiB each, as the loss on the fp32 logits: `cross_entropy` and
its two backward nodes, `LogSoftmaxBackward0` and `NllLossBackward0`. It gives no warning about the
peak; the waste is established against the fixed control (7,059 MiB).

### How it was run

`memsage run --torch` on the bug, one launch, 2026-11-25, in the case's own environment. An earlier
verification on 2026-11-10 with an older build ran the bug and the control three times each.

| | 2026-11-25 run | 2026-11-10 run |
|---|---|---|
| MemSage build | `30fe9325` (1.0.0, MemScope analysis and deep provider) | `95c86a8d` (1.0.0, MemScope analysis) |
| Python | CPython 3.12.15 | CPython 3.12.15 |
| PyTorch | 2.10.0+cu130 | 2.10.0+cu130 |
| Libraries | unsloth 2026.5.2, unsloth_zoo 2026.5.1, transformers 5.5.0, peft 0.21.2, trl 0.24.0 | the same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | the same model |

### What MemSage reported on the bug

2026-11-25 (build `30fe9325`):

| | |
|---|---|
| GPU peak | 15,895.9 MiB, in backward |
| Largest sites | `cross_entropy`, `LogSoftmaxBackward0`, `NllLossBackward0`: 3,880.0 MiB each |

3,880.0 MiB is the size of the fp32 (4,096 x 248,320) logits tensor.

The older build did not attribute this peak: on 2026-11-10 (build `95c86a8d`) 86% of it had no call site.

```text
NO SUSTAINED GROWTH
No sustained CUDA growth over steps 3-8
  GPU peak        15,895.9 MiB      highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  cuda:0 peak by phase
                  15,895.0 MiB      tracked requested bytes; step 2 in backward; steady 15,895.0 MiB in backward (steps
                                    2-3), 0 MiB; startup 15,828.6 MiB in backward; usage layer unavailable (baseline not
                                    yet active)
    call site     13,640.0 MiB      no call site (not captured budget); 86% of the peak; from B's peak, built from step
                                    2
    other sites   2,255.0 MiB       14% of the peak
```

### How MemSage points to the problem

The newer report shows that most of a 15.5 GiB peak is three logits-sized fp32 buffers in the loss and
its backward. A user who expects Unsloth's fused loss, which never builds full fp32 logits, sees that
the stock cross-entropy is running instead. That leads to checking `model.loss_function`, which is the
stock `ForCausalLMLoss`, and to the loss-mapping patch that unsloth-zoo#656 extends.

### Control

Not rerun on 2026-11-25. On 2026-11-10 (build `95c86a8d`, 3 launches) MemSage reported the control's
peak exactly, 7,059.3 MiB, also in backward of step 2 (steady 7,048.0 MiB); 37% of it had no call
site. Neither report names a finding; both carry `NO SUSTAINED GROWTH`.

### What the report does and does not say

- With the newer build it names the loss and its fp32 backward as the peak's largest holders.
- It does not name `logits.float()` or say that the wrong loss function is mapped.
- Both variants peak in backward; the waste shows by comparing with the control.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-10 | `95c86a8d` | bug and control without MemSage, 3 each | 6/6 reproduced, identical peak bytes |
| 2026-11-10 | `95c86a8d` | bug under `run --torch` x3 | 3/3 exact peak in backward, all 8 steps captured; 86% without a call site |
| 2026-11-10 | `95c86a8d` | control under `run --torch` x3 | 3/3 exact peak in backward, all 8 steps captured |
| 2026-11-25 | `30fe9325` | bug under `run --torch` x1 | exact peak in backward; loss sites named |

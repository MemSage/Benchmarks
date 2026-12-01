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
peak.

### How it was run

`memsage run --torch` on the bug, one launch, 2026-11-25, in the case's own environment, then
`memsage report` on the capture. `memsage preflight` was not run. An earlier verification on
2026-11-10 (build `95c86a8d`, three launches) gave the same peak in backward, but 86% of it had no
call site.

| | |
|---|---|
| MemSage build | `30fe9325` (1.0.0, MemScope analysis and deep provider) |
| Python | CPython 3.12.15 |
| PyTorch | 2.10.0+cu130 |
| Libraries | unsloth 2026.5.2, unsloth_zoo 2026.5.1, transformers 5.5.0, peft 0.21.2, trl 0.24.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch` on build `30fe9325`, launched 2026-11-25; the text is `memsage report --color never <capture>` on that capture (paths shortened).

```text
memsage · torch · overhead not measured   collector 13.5 ms CPU/s, peak RSS 55.5 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (no target process sample)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       3,740.6 MiB       highest resident memory of the training process
  /dev/shm        0 MiB             1 files this job maps or holds (1 unlinked, size unknown); mount 0% of 31,175.4 MiB
                                    used

GPU MEMORY
  GPU peak        15,895.9 MiB      highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  allocator peak  15,895.9 MiB      the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   17,608.0 MiB      allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  15,895.0 MiB      tracked requested bytes; step 2 in backward; steady 15,895.0 MiB in backward (steps
                                    2-3), 0 MiB; startup 15,828.6 MiB in backward; batches during step 2 unknown (no
                                    batch from a DataLoader was seen); usage layer unavailable (baseline not yet active)
    INTERMEDIATE  7,760.0 MiB       49% of the peak
    ACTIVATION    5,920.0 MiB       37% of the peak
    PARAMETER     2,157.4 MiB       14% of the peak
    call site     3,880.0 MiB       cross_entropy:3504 (torch) <- fixed_cross_entropy:36 <- ForCausalLMLoss:66 <-
                                    Qwen3_5ForConditio; ACTIVATION; 24% of the peak; from B's peak, built from step 2
    call site     3,880.0 MiB       LogSoftmaxBackward0 ← cross_entropy:3504 (torch) <- fixed_cross_entropy:36 <-
                                    ForCausalLMLoss:66; INTERMEDIATE; 24% of the peak
    call site     3,880.0 MiB       NllLossBackward0 ← run:107 <- run:71 <- main:115; INTERMEDIATE; 24% of the peak
    call site     2,147.2 MiB       _materialize_copy:787 <- spawn_materialize.<locals>._job:801; PARAMETER; 14% of the
                                    peak
    call site     1,940.0 MiB       Linear.forward:134 (torch) <- Qwen3_5ForConditionalGeneration.forward:1934 <-
                                    can_return_tuple.<; ACTIVATION; 12% of the peak
    other sites   167.8 MiB         1% of the peak
  cuda:0 allocator at peak
                  17,608.0 MiB      reserved; read at the boundary after step 2; allocated 4,226.0 MiB, active 4,226.0
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 13,382.0
                                    MiB: 3,900.0 MiB in split blocks, 9,482.0 MiB other; outside the allocator
                                    unavailable (no target process sample)
  cuda:0 outside the allocator
                  unavailable (no target process sample)
                                    outside the allocator: not judged (no target process sample)
  cuda:0 outside the step
                  11,968.6 MiB      tracked requested bytes, not in the step peaks; setup 11,968.6 MiB (until the first
                                    training signal; includes step 1's forward); at its end reading, 5,354.5 MiB of
                                    reserved memory gained while it was open was not allocated (5,354.5 MiB free cache;
                                    reserved 0 MiB -> 13,424.0 MiB, live back to 8,068.6 MiB): held by the allocator,
                                    not by the program; setup's call sites not known (step 1's recorded peak, 15,828.6
                                    MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 19,981 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 84.9%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%); baseline partly dynamic: 1 entries, 20.0 MiB

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `GPU peak        15,895.9 MiB`: the exact peak, `step 2 in backward`.
- `call site     3,880.0 MiB       cross_entropy:3504 (torch) <- fixed_cross_entropy:36 <- ForCausalLMLoss:66`: the stock loss runs on fp32 logits; 3,880.0 MiB is the size of the fp32 (4,096 x 248,320) logits tensor.
- `call site     3,880.0 MiB       LogSoftmaxBackward0 ← cross_entropy:3504` and `NllLossBackward0`: two more logits-sized buffers in the loss's backward.
- Together the three sites are 73% of the peak.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report shows that most of a 15.5 GiB peak is three logits-sized fp32 buffers in the loss and
its backward, under `ForCausalLMLoss`. A user who expects Unsloth's fused loss, which never builds full
fp32 logits, sees that the stock cross-entropy is running instead. That leads to checking
`model.loss_function`, which is the stock `ForCausalLMLoss`, and to the loss-mapping patch that
unsloth-zoo#656 extends.
